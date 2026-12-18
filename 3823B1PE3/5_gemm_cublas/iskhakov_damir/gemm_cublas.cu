#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckCudaError(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

void CheckCublasStatus(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": cuBLAS error " +
                                 std::to_string(static_cast<int>(status)));
    }
}

cublasHandle_t GetCublasHandle() {
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        CheckCublasStatus(cublasCreate(&handle), "cublasCreate");
        CheckCublasStatus(
            cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH),
            "cublasSetMathMode");
    }
    return handle;
}

float* deviceMatrixA = nullptr;
float* deviceMatrixB = nullptr;
float* deviceMatrixC = nullptr;
std::size_t deviceCapacity = 0;

float* pinnedInputA = nullptr;
float* pinnedInputB = nullptr;
float* pinnedOutputC = nullptr;
std::size_t pinnedCapacity = 0;

void EnsurePinnedCapacity(std::size_t elementCount) {
    if (elementCount <= pinnedCapacity) {
        return;
    }
    if (pinnedInputA) {
        cudaFreeHost(pinnedInputA);
        cudaFreeHost(pinnedInputB);
        cudaFreeHost(pinnedOutputC);
    }
    pinnedCapacity = elementCount + elementCount / 4;
    CheckCudaError(cudaMallocHost(&pinnedInputA, pinnedCapacity * sizeof(float)),
                   "cudaMallocHost(A)");
    CheckCudaError(cudaMallocHost(&pinnedInputB, pinnedCapacity * sizeof(float)),
                   "cudaMallocHost(B)");
    CheckCudaError(cudaMallocHost(&pinnedOutputC, pinnedCapacity * sizeof(float)),
                   "cudaMallocHost(C)");
}

} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    const std::size_t elementCount = static_cast<std::size_t>(n) * n;
    if (elementCount == 0) {
        return {};
    }
    const std::size_t byteCount = elementCount * sizeof(float);

    if (elementCount > deviceCapacity) {
        if (deviceMatrixA) cudaFree(deviceMatrixA);
        if (deviceMatrixB) cudaFree(deviceMatrixB);
        if (deviceMatrixC) cudaFree(deviceMatrixC);
        deviceCapacity = elementCount + elementCount / 4;
        CheckCudaError(cudaMalloc(&deviceMatrixA, deviceCapacity * sizeof(float)),
                       "cudaMalloc(A)");
        CheckCudaError(cudaMalloc(&deviceMatrixB, deviceCapacity * sizeof(float)),
                       "cudaMalloc(B)");
        CheckCudaError(cudaMalloc(&deviceMatrixC, deviceCapacity * sizeof(float)),
                       "cudaMalloc(C)");
    }
    EnsurePinnedCapacity(elementCount);

    std::memcpy(pinnedInputA, a.data(), byteCount);
    std::memcpy(pinnedInputB, b.data(), byteCount);

    CheckCudaError(cudaMemcpyAsync(deviceMatrixA, pinnedInputA, byteCount,
                                   cudaMemcpyHostToDevice),
                   "cudaMemcpyAsync H2D (A)");
    CheckCudaError(cudaMemcpyAsync(deviceMatrixB, pinnedInputB, byteCount,
                                   cudaMemcpyDeviceToHost),
                   "cudaMemcpyAsync H2D (B)");

    const float alphaValue = 1.0f;
    const float betaValue = 0.0f;
    cublasHandle_t handle = GetCublasHandle();
    CheckCublasStatus(
        cublasSgemm(handle,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    n, n, n,
                    &alphaValue,
                    deviceMatrixB, n,
                    deviceMatrixA, n,
                    &betaValue,
                    deviceMatrixC, n),
        "cublasSgemm");

    std::vector<float> result(elementCount);

    CheckCudaError(cudaMemcpyAsync(pinnedOutputC, deviceMatrixC, byteCount,
                                   cudaMemcpyDeviceToHost),
                   "cudaMemcpyAsync D2H");
    CheckCudaError(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::memcpy(result.data(), pinnedOutputC, byteCount);

    return result;
}

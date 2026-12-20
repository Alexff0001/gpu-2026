#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

using DeviceBuffer = std::unique_ptr<float, decltype(&cudaFree)>;

DeviceBuffer AllocateDevice(std::size_t count) {
    float* buffer = nullptr;
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&buffer), count * sizeof(float)), "cudaMalloc");
    return DeviceBuffer(buffer, &cudaFree);
}

void CheckCublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
    }
}

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix order must be nonnegative");
    }
    const auto count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument("Expected two n by n matrices");
    }
    if (count == 0) {
        return {};
    }

    auto device_a = AllocateDevice(count);
    auto device_b = AllocateDevice(count);
    auto device_c = AllocateDevice(count);
    const auto bytes = count * sizeof(float);
    CheckCuda(cudaMemcpy(device_a.get(), a.data(), bytes, cudaMemcpyHostToDevice), "Copy A to GPU");
    CheckCuda(cudaMemcpy(device_b.get(), b.data(), bytes, cudaMemcpyHostToDevice), "Copy B to GPU");

    cublasHandle_t raw_handle = nullptr;
    CheckCublas(cublasCreate(&raw_handle), "cublasCreate");
    const std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, decltype(&cublasDestroy)>
        handle(raw_handle, &cublasDestroy);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    // The row-major buffers appear transposed to cuBLAS, so compute C^T = B^T A^T.
    CheckCublas(cublasSgemm(handle.get(), CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                           &alpha, device_b.get(), n, device_a.get(), n, &beta, device_c.get(), n),
                "cublasSgemm");

    std::vector<float> result(count);
    CheckCuda(cudaMemcpy(result.data(), device_c.get(), bytes, cudaMemcpyDeviceToHost), "Copy C from GPU");
    return result;
}

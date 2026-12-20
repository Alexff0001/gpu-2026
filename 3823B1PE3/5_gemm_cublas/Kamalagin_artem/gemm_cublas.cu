#include "gemm_cublas.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace {

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void checkBlas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(cublasGetStatusString(status));
    }
}

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (n < 0 || a.size() != count || b.size() != count) {
        throw std::invalid_argument("Expected two n by n matrices");
    }
    if (n == 0) return {};

    const std::size_t bytes = count * sizeof(float);
    float* data = nullptr;
    checkCuda(cudaMalloc(&data, 3 * bytes));
    const std::unique_ptr<float, decltype(&cudaFree)> allocation(data, cudaFree);
    float* deviceB = data + count;
    float* deviceC = deviceB + count;
    checkCuda(cudaMemcpy(data, a.data(), bytes, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(deviceB, b.data(), bytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle = nullptr;
    checkBlas(cublasCreate(&handle));
    const std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, decltype(&cublasDestroy)>
        ownedHandle(handle, cublasDestroy);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // In column-major order the same storage holds C^T = B^T * A^T.
    checkBlas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                         &alpha, deviceB, n, data, n, &beta, deviceC, n));

    std::vector<float> result(count);
    checkCuda(cudaMemcpy(result.data(), deviceC, bytes, cudaMemcpyDeviceToHost));
    return result;
}

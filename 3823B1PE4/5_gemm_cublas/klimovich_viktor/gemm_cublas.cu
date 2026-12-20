#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdexcept>

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t error = (call);                                   \
        if (error != cudaSuccess) {                                   \
            throw std::runtime_error(cudaGetErrorString(error));      \
        }                                                             \
    } while (0)

#define CUBLAS_CHECK(call)                                            \
    do {                                                              \
        cublasStatus_t status = (call);                               \
        if (status != CUBLAS_STATUS_SUCCESS) {                        \
            throw std::runtime_error("cuBLAS error");                 \
        }                                                             \
    } while (0)

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    std::vector<float> c(static_cast<size_t>(n) * n);
    if (n <= 0) {
        return c;
    }

    const size_t bytes = c.size() * sizeof(float);
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    cublasHandle_t handle = nullptr;

    try {
        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));
        CUDA_CHECK(cudaMalloc(&d_c, bytes));
        CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

        CUBLAS_CHECK(cublasCreate(&handle));

        const float alpha = 1.0f;
        const float beta = 0.0f;
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, n, n,
                                 &alpha, d_b, n, d_a, n,
                                 &beta, d_c, n));

        CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    } catch (...) {
        cublasDestroy(handle);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw;
    }

    cublasDestroy(handle);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return c;
}

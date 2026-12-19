#include "gemm_cublas.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <stdexcept>
#include <limits>
#include <cstddef>

std::vector<float> GemmCUBLAS(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int n
) {
    if (n <= 0) {
        throw std::invalid_argument("Matrix size must be positive");
    }

    size_t matrix_size = static_cast<size_t>(n) * n;

    if (a.size() != matrix_size || b.size() != matrix_size) {
        throw std::invalid_argument("Matrix dimensions do not match n");
    }

    if (matrix_size > std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw std::length_error("Matrix is too large");
    }

    size_t bytes = matrix_size * sizeof(float);

    std::vector<float> c(matrix_size);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;

    cublasHandle_t handle = nullptr;

    cudaError_t cuda_err = cudaMalloc(&d_a, bytes);

    if (cuda_err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(cuda_err));
    }

    cuda_err = cudaMalloc(&d_b, bytes);

    if (cuda_err != cudaSuccess) {
        cudaFree(d_a);
        throw std::runtime_error(cudaGetErrorString(cuda_err));
    }

    cuda_err = cudaMalloc(&d_c, bytes);

    if (cuda_err != cudaSuccess) {
        cudaFree(d_a);
        cudaFree(d_b);
        throw std::runtime_error(cudaGetErrorString(cuda_err));
    }

    cuda_err = cudaMemcpy(
        d_a, a.data(), bytes, cudaMemcpyHostToDevice
    );

    if (cuda_err != cudaSuccess) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw std::runtime_error(cudaGetErrorString(cuda_err));
    }

    cuda_err = cudaMemcpy(
        d_b, b.data(), bytes, cudaMemcpyHostToDevice
    );

    if (cuda_err != cudaSuccess) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw std::runtime_error(cudaGetErrorString(cuda_err));
    }

    cublasStatus_t status = cublasCreate(&handle);

    if (status != CUBLAS_STATUS_SUCCESS) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw std::runtime_error("Failed to create cuBLAS handle");
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    status = cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        n,
        n,
        &alpha,
        d_b,
        n,
        d_a,
        n,
        &beta,
        d_c,
        n
    );

    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(handle);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw std::runtime_error("cuBLAS matrix multiplication failed");
    }

    cuda_err = cudaMemcpy(
        c.data(), d_c, bytes, cudaMemcpyDeviceToHost
    );

    cublasDestroy(handle);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    if (cuda_err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(cuda_err));
    }

    return c;
}
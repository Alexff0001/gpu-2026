
#include "naive_gemm_cuda.h"

#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <limits>
#include <cstddef>

__global__ void NaiveGemmKernel(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    // Определяем координаты элемента результирующей матрицы
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float sum = 0.0f;

        // Вычисляем скалярное произведение строки A и столбца B
        for (int k = 0; k < n; ++k) {
            sum += a[row * n + k] * b[k * n + col];
        }

        // Записываем результат
        c[row * n + col] = sum;
    }
}

std::vector<float> NaiveGemmCUDA(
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

    cudaError_t err = cudaMalloc(&d_a, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMalloc(&d_b, bytes);
    if (err != cudaSuccess) {
        cudaFree(d_a);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMalloc(&d_c, bytes);
    if (err != cudaSuccess) {
        cudaFree(d_a);
        cudaFree(d_b);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    constexpr int block_x = 16;
    constexpr int block_y = 16;

    dim3 threads(block_x, block_y);
    dim3 blocks(
        (n + block_x - 1) / block_x,
        (n + block_y - 1) / block_y
    );

    NaiveGemmKernel<<<blocks, threads>>>(d_a, d_b, d_c, n);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    return c;
}

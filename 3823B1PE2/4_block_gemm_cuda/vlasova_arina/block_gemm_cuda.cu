#include "block_gemm_cuda.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <limits>
#include <cstddef>

constexpr int BLOCK_SIZE = 16;

__global__ void BlockGemmKernel(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    __shared__ float shared_a[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float shared_b[BLOCK_SIZE][BLOCK_SIZE];

    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;

    float sum = 0.0f;

    int block_count = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (int block = 0; block < block_count; ++block) {

        int a_col = block * BLOCK_SIZE + threadIdx.x;
        int b_row = block * BLOCK_SIZE + threadIdx.y;

        if (row < n && a_col < n) {
            shared_a[threadIdx.y][threadIdx.x] =
                a[row * n + a_col];
        } else {
            shared_a[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (b_row < n && col < n) {
            shared_b[threadIdx.y][threadIdx.x] =
                b[b_row * n + col];
        } else {
            shared_b[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int k = 0; k < BLOCK_SIZE; ++k) {
            sum += shared_a[threadIdx.y][k] *
                   shared_b[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

std::vector<float> BlockGemmCUDA(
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

    dim3 threads(BLOCK_SIZE, BLOCK_SIZE);

    dim3 blocks(
        (n + BLOCK_SIZE - 1) / BLOCK_SIZE,
        (n + BLOCK_SIZE - 1) / BLOCK_SIZE
    );

    BlockGemmKernel<<<blocks, threads>>>(d_a, d_b, d_c, n);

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

#include "naive_gemm_cuda.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>

#ifndef ROWS
#define ROWS 8
#endif

#ifndef BLOCK_Y
#define BLOCK_Y 16
#endif

__global__ void NaiveGemmKernel(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    int row = (blockIdx.y * blockDim.y + threadIdx.y) * ROWS;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n) {
        return;
    }

    float sums[ROWS] = {};

    for (int k = 0; k < n; ++k) {
        float b_value = b[k * n + col];

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (row + r < n) {
                sums[r] += a[(row + r) * n + k] * b_value;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (row + r < n) {
            c[(row + r) * n + col] = sums[r];
        }
    }
}

static void checkCuda(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

std::vector<float> NaiveGemmCUDA(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int n
) {
    if (n <= 0) {
        return {};
    }

    const size_t count = static_cast<size_t>(n) * n;
    const size_t bytes = count * sizeof(float);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;

    std::vector<float> result;

    try {
        checkCuda(cudaMalloc(&d_a, bytes));
        checkCuda(cudaMalloc(&d_b, bytes));
        checkCuda(cudaMalloc(&d_c, bytes));

        checkCuda(cudaMemcpy(
            d_a, a.data(), bytes,
            cudaMemcpyHostToDevice
        ));

        checkCuda(cudaMemcpy(
            d_b, b.data(), bytes,
            cudaMemcpyHostToDevice
        ));

        dim3 block(32, BLOCK_Y);

        dim3 grid(
            (n + block.x - 1) / block.x,
            (n + block.y * ROWS - 1) /
            (block.y * ROWS)
        );

        NaiveGemmKernel<<<grid, block>>>(
            d_a, d_b, d_c, n
        );

        checkCuda(cudaGetLastError());

        result.resize(count);

        checkCuda(cudaMemcpy(
            result.data(), d_c, bytes,
            cudaMemcpyDeviceToHost
        ));
    }
    catch (...) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw;
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return result;
}

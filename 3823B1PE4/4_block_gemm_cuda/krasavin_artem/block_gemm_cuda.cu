#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr int tileSize = 16;

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template<bool hasBoundary>
__global__ void BlockKernel(const float* __restrict__ a, const float* __restrict__ b,
                            float* __restrict__ c, int n) {
    __shared__ float tileA[tileSize][tileSize];
    __shared__ float tileB[tileSize][tileSize];
    __shared__ float tileC[tileSize][tileSize];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int row = blockIdx.y * tileSize + y;
    const int column = blockIdx.x * tileSize + x;
    const std::size_t rowStart = static_cast<std::size_t>(row) * n;
    float sum = 0.0f;

    for (int offset = 0; offset < n; offset += tileSize) {
        const std::size_t aIndex = rowStart + offset + x;
        const std::size_t bIndex = static_cast<std::size_t>(offset + y) * n + column;
        if constexpr (hasBoundary) {
            tileA[y][x] = (row < n && offset + x < n) ? a[aIndex] : 0.0f;
            tileB[y][x] = (offset + y < n && column < n) ? b[bIndex] : 0.0f;
        } else {
            tileA[y][x] = a[aIndex];
            tileB[y][x] = b[bIndex];
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < tileSize; ++k) {
            sum = fmaf(tileA[y][k], tileB[k][x], sum);
        }
        tileC[y][x] = sum;
        __syncthreads();
    }

    if (!hasBoundary || (row < n && column < n)) {
        c[rowStart + column] = tileC[y][x];
    }
}

}

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix dimension must be non-negative");
    }
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument("Each input matrix must contain n * n elements");
    }
    if (count == 0) {
        return {};
    }
    if (count > std::numeric_limits<std::size_t>::max() / (3 * sizeof(float))) {
        throw std::length_error("Matrices are too large for a CUDA allocation");
    }

    const std::size_t bytes = count * sizeof(float);
    float* data = nullptr;
    CheckCuda(cudaMalloc(&data, 3 * bytes), "cudaMalloc");
    const std::unique_ptr<float, decltype(&cudaFree)> buffer(data, cudaFree);
    float* deviceA = data;
    float* deviceB = data + count;
    float* deviceC = data + 2 * count;
    CheckCuda(cudaMemcpy(deviceA, a.data(), bytes, cudaMemcpyHostToDevice), "upload matrix A");
    CheckCuda(cudaMemcpy(deviceB, b.data(), bytes, cudaMemcpyHostToDevice), "upload matrix B");

    const int blocks = 1 + (n - 1) / tileSize;
    const dim3 grid(blocks, blocks);
    const dim3 threads(tileSize, tileSize);
    if (n % tileSize == 0) {
        BlockKernel<false><<<grid, threads>>>(deviceA, deviceB, deviceC, n);
    } else {
        BlockKernel<true><<<grid, threads>>>(deviceA, deviceB, deviceC, n);
    }
    CheckCuda(cudaGetLastError(), "launch tiled matrix multiplication");

    std::vector<float> result(count);
    CheckCuda(cudaMemcpy(result.data(), deviceC, bytes, cudaMemcpyDeviceToHost), "download matrix C");
    return result;
}

#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr int blockColumns = 32;
constexpr int blockRows = 8;
constexpr int rowsPerThread = 4;
constexpr int outputRows = blockRows * rowsPerThread;
constexpr int outputColumns = 2 * blockColumns;

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

__global__ void NaiveKernel(const float* __restrict__ a, const float* __restrict__ b,
                            float* __restrict__ c, int n) {
    const int row = blockIdx.y * blockRows + threadIdx.y;
    const int column = blockIdx.x * blockColumns + threadIdx.x;
    if (row >= n || column >= n) {
        return;
    }

    const std::size_t rowStart = static_cast<std::size_t>(row) * n;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[rowStart + k], b[static_cast<std::size_t>(k) * n + column], sum);
    }
    c[rowStart + column] = sum;
}

__global__ void RegisterBlockedNaiveKernel(const float* __restrict__ a, const float* __restrict__ b,
                                           float* __restrict__ c, int n) {
    const int firstRow = blockIdx.y * outputRows + threadIdx.y;
    const int column = blockIdx.x * outputColumns + threadIdx.x;
    const std::size_t rowStart = static_cast<std::size_t>(firstRow) * n;
    const std::size_t rowStride = static_cast<std::size_t>(blockRows) * n;
    float firstSums[rowsPerThread] = {};
    float secondSums[rowsPerThread] = {};

    #pragma unroll 4
    for (int k = 0; k < n; ++k) {
        const std::size_t bIndex = static_cast<std::size_t>(k) * n + column;
        const float first = b[bIndex];
        const float second = b[bIndex + blockColumns];
        #pragma unroll
        for (int r = 0; r < rowsPerThread; ++r) {
            const float value = a[rowStart + r * rowStride + k];
            firstSums[r] = fmaf(value, first, firstSums[r]);
            secondSums[r] = fmaf(value, second, secondSums[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < rowsPerThread; ++r) {
        const std::size_t index = rowStart + r * rowStride + column;
        c[index] = firstSums[r];
        c[index + blockColumns] = secondSums[r];
    }
}

}

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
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

    const dim3 threads(blockColumns, blockRows);
    if (n % outputColumns == 0) {
        const dim3 grid(n / outputColumns, n / outputRows);
        RegisterBlockedNaiveKernel<<<grid, threads>>>(deviceA, deviceB, deviceC, n);
    } else {
        const dim3 grid(1 + (n - 1) / blockColumns, 1 + (n - 1) / blockRows);
        NaiveKernel<<<grid, threads>>>(deviceA, deviceB, deviceC, n);
    }
    CheckCuda(cudaGetLastError(), "launch naive matrix multiplication");

    std::vector<float> result(count);
    CheckCuda(cudaMemcpy(result.data(), deviceC, bytes, cudaMemcpyDeviceToHost), "download matrix C");
    return result;
}

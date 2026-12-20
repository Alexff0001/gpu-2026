#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace {

constexpr int kBlockSize = 16;

__global__ void block_gemm_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int n) {

    __shared__ float sharedA[kBlockSize][kBlockSize];
    __shared__ float sharedB[kBlockSize][kBlockSize];

    const int row = blockIdx.y * kBlockSize + threadIdx.y;
    const int col = blockIdx.x * kBlockSize + threadIdx.x;

    float sum = 0.0f;

    const int blockCount = (n + kBlockSize - 1) / kBlockSize;

    for (int block = 0; block < blockCount; ++block) {
        const int aCol = block * kBlockSize + threadIdx.x;
        const int bRow = block * kBlockSize + threadIdx.y;

        if (row < n && aCol < n) {
            sharedA[threadIdx.y][threadIdx.x] =
                a[row * n + aCol];
        } else {
            sharedA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (bRow < n && col < n) {
            sharedB[threadIdx.y][threadIdx.x] =
                b[bRow * n + col];
        } else {
            sharedB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kBlockSize; ++k) {
            sum += sharedA[threadIdx.y][k] *
                   sharedB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

}  // namespace

std::vector<float> BlockGemmCUDA(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int n) {

    if (n < 0) {
        throw std::invalid_argument("Matrix size cannot be negative");
    }

    if (n == 0) {
        return {};
    }

    const std::size_t matrixSize =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(n);

    if (a.size() != matrixSize || b.size() != matrixSize) {
        throw std::invalid_argument("Invalid matrix dimensions");
    }

    std::vector<float> c(matrixSize);

    float* deviceA = nullptr;
    float* deviceB = nullptr;
    float* deviceC = nullptr;

    try {
        const std::size_t bytes = matrixSize * sizeof(float);

        check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&deviceA), bytes),
            "cudaMalloc deviceA");

        check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&deviceB), bytes),
            "cudaMalloc deviceB");

        check_cuda(
            cudaMalloc(reinterpret_cast<void**>(&deviceC), bytes),
            "cudaMalloc deviceC");

        check_cuda(
            cudaMemcpy(deviceA, a.data(), bytes, cudaMemcpyHostToDevice),
            "cudaMemcpy deviceA");

        check_cuda(
            cudaMemcpy(deviceB, b.data(), bytes, cudaMemcpyHostToDevice),
            "cudaMemcpy deviceB");

        const dim3 threads(kBlockSize, kBlockSize);

        const dim3 blocks(
            (n + kBlockSize - 1) / kBlockSize,
            (n + kBlockSize - 1) / kBlockSize);

        block_gemm_kernel<<<blocks, threads>>>(
            deviceA, deviceB, deviceC, n);

        check_cuda(cudaGetLastError(), "block_gemm_kernel launch");
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        check_cuda(
            cudaMemcpy(c.data(), deviceC, bytes, cudaMemcpyDeviceToHost),
            "cudaMemcpy result");

    } catch (...) {
        if (deviceA != nullptr) {
            cudaFree(deviceA);
        }
        if (deviceB != nullptr) {
            cudaFree(deviceB);
        }
        if (deviceC != nullptr) {
            cudaFree(deviceC);
        }
        throw;
    }

    cudaFree(deviceA);
    cudaFree(deviceB);
    cudaFree(deviceC);

    return c;
}

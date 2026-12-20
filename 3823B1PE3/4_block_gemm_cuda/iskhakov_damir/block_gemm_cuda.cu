#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kTileSize = 64;
constexpr int kInnerSize = 16;
constexpr int kThreadsX = 16;
constexpr int kThreadsY = 16;
constexpr int kOutputsPerThread = kTileSize / kThreadsX;

void CheckCudaError(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

__global__ void SmallGemmKernel(const float* __restrict__ matrixA,
                                const float* __restrict__ matrixB,
                                float* __restrict__ matrixC,
                                int matrixSize) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= matrixSize || column >= matrixSize) {
        return;
    }
    float sum = 0.0f;
    for (int innerIndex = 0; innerIndex < matrixSize; ++innerIndex) {
        sum = fmaf(matrixA[row * matrixSize + innerIndex],
                   matrixB[innerIndex * matrixSize + column],
                   sum);
    }
    matrixC[row * matrixSize + column] = sum;
}

__global__ void BlockGemmKernel(const float* __restrict__ matrixA,
                                const float* __restrict__ matrixB,
                                float* __restrict__ matrixC,
                                int matrixSize) {
    __shared__ float tileA[kTileSize][kInnerSize];
    __shared__ float tileB[kInnerSize][kTileSize];

    const int blockRow = blockIdx.y * kTileSize;
    const int blockColumn = blockIdx.x * kTileSize;
    const int tileCount = matrixSize / kInnerSize;

    float sums[kOutputsPerThread][kOutputsPerThread] = {};

    for (int tileIndex = 0; tileIndex < tileCount; ++tileIndex) {
        const int innerStart = tileIndex * kInnerSize;

        #pragma unroll
        for (int rowOffset = 0; rowOffset < kTileSize; rowOffset += kThreadsY) {
            const int sharedRow = threadIdx.y + rowOffset;
            tileA[sharedRow][threadIdx.x] =
                matrixA[(blockRow + sharedRow) * matrixSize + innerStart + threadIdx.x];
        }

        #pragma unroll
        for (int columnOffset = 0; columnOffset < kTileSize; columnOffset += kThreadsX) {
            tileB[threadIdx.y][threadIdx.x + columnOffset] =
                matrixB[(innerStart + threadIdx.y) * matrixSize +
                        blockColumn + threadIdx.x + columnOffset];
        }

        __syncthreads();

        #pragma unroll
        for (int innerIndex = 0; innerIndex < kInnerSize; ++innerIndex) {
            float aValues[kOutputsPerThread];
            #pragma unroll
            for (int rowIndex = 0; rowIndex < kOutputsPerThread; ++rowIndex) {
                aValues[rowIndex] = tileA[threadIdx.y * kOutputsPerThread + rowIndex][innerIndex];
            }
            const float4 bValues = *reinterpret_cast<const float4*>(
                &tileB[innerIndex][threadIdx.x * kOutputsPerThread]);

            #pragma unroll
            for (int rowIndex = 0; rowIndex < kOutputsPerThread; ++rowIndex) {
                sums[rowIndex][0] = fmaf(aValues[rowIndex], bValues.x, sums[rowIndex][0]);
                sums[rowIndex][1] = fmaf(aValues[rowIndex], bValues.y, sums[rowIndex][1]);
                sums[rowIndex][2] = fmaf(aValues[rowIndex], bValues.z, sums[rowIndex][2]);
                sums[rowIndex][3] = fmaf(aValues[rowIndex], bValues.w, sums[rowIndex][3]);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int rowIndex = 0; rowIndex < kOutputsPerThread; ++rowIndex) {
        const int resultRow = blockRow + threadIdx.y * kOutputsPerThread + rowIndex;
        float4* outputRow = reinterpret_cast<float4*>(
            matrixC + resultRow * matrixSize +
            blockColumn + threadIdx.x * kOutputsPerThread);
        outputRow->x = sums[rowIndex][0];
        outputRow->y = sums[rowIndex][1];
        outputRow->z = sums[rowIndex][2];
        outputRow->w = sums[rowIndex][3];
    }
}

float* deviceMatrixA = nullptr;
float* deviceMatrixB = nullptr;
float* deviceMatrixC = nullptr;
std::size_t deviceCapacity = 0;

} // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    const std::size_t elementCount = static_cast<std::size_t>(n) * n;
    if (elementCount == 0) {
        return {};
    }

    if (elementCount > deviceCapacity) {
        if (deviceMatrixA) cudaFree(deviceMatrixA);
        if (deviceMatrixB) cudaFree(deviceMatrixB);
        if (deviceMatrixC) cudaFree(deviceMatrixC);
        deviceCapacity = elementCount + elementCount / 4;
        CheckCudaError(cudaMalloc(&deviceMatrixA, deviceCapacity * sizeof(float)),
                       "cudaMalloc(A)");
        CheckCudaError(cudaMalloc(&deviceMatrixB, deviceCapacity * sizeof(float)),
                       "cudaMalloc(B)");
        CheckCudaError(cudaMalloc(&deviceMatrixC, deviceCapacity * sizeof(float)),
                       "cudaMalloc(C)");
    }

    CheckCudaError(
        cudaMemcpy(deviceMatrixA, a.data(), elementCount * sizeof(float),
                   cudaMemcpyHostToDevice),
        "cudaMemcpy H2D (A)");
    CheckCudaError(
        cudaMemcpy(deviceMatrixB, b.data(), elementCount * sizeof(float),
                   cudaMemcpyHostToDevice),
        "cudaMemcpy H2D (B)");

    if (n >= kTileSize) {
        const dim3 blockSize(kThreadsX, kThreadsY);
        const dim3 gridSize(n / kTileSize, n / kTileSize);
        BlockGemmKernel<<<gridSize, blockSize>>>(deviceMatrixA, deviceMatrixB,
                                                 deviceMatrixC, n);
    } else {
        const dim3 blockSize(16, 16);
        const dim3 gridSize((n + 15) / 16, (n + 15) / 16);
        SmallGemmKernel<<<gridSize, blockSize>>>(deviceMatrixA, deviceMatrixB,
                                                 deviceMatrixC, n);
    }
    CheckCudaError(cudaGetLastError(), "kernel launch");

    std::vector<float> result(elementCount);

    CheckCudaError(
        cudaMemcpy(result.data(), deviceMatrixC, elementCount * sizeof(float),
                   cudaMemcpyDeviceToHost),
        "cudaMemcpy D2H");

    return result;
}

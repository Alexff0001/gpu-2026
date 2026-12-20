#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace {

constexpr int kThreadsPerBlock = 16;

__global__ void naive_gemm_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int n) {

    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < n) {
        float sum = 0.0f;

        for (int k = 0; k < n; ++k) {
            sum += a[row * n + k] * b[k * n + col];
        }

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

std::vector<float> NaiveGemmCUDA(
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

        const dim3 threads(kThreadsPerBlock, kThreadsPerBlock);

        const dim3 blocks(
            (n + kThreadsPerBlock - 1) / kThreadsPerBlock,
            (n + kThreadsPerBlock - 1) / kThreadsPerBlock);

        naive_gemm_kernel<<<blocks, threads>>>(
            deviceA, deviceB, deviceC, n);

        check_cuda(cudaGetLastError(), "naive_gemm_kernel launch");
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        check_cuda(
            cudaMemcpy(deviceC, deviceC, 0, cudaMemcpyDeviceToHost),
            "CUDA synchronization");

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

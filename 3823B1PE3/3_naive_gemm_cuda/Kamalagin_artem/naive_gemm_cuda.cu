#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <stdexcept>

namespace {

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

__global__ void multiply(const float* a, const float* b, float* c, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;

    const std::size_t rowStart = static_cast<std::size_t>(row) * n;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[rowStart + k], b[static_cast<std::size_t>(k) * n + col], sum);
    }
    c[rowStart + col] = sum;
}

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (n < 0 || a.size() != count || b.size() != count) {
        throw std::invalid_argument("Expected two n by n matrices");
    }
    if (n == 0) return {};

    const std::size_t bytes = count * sizeof(float);
    float* data = nullptr;
    checkCuda(cudaMalloc(&data, 3 * bytes));
    const std::unique_ptr<float, decltype(&cudaFree)> allocation(data, cudaFree);
    float* deviceB = data + count;
    float* deviceC = deviceB + count;
    checkCuda(cudaMemcpy(data, a.data(), bytes, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(deviceB, b.data(), bytes, cudaMemcpyHostToDevice));

    const dim3 threads(32, 8);
    const dim3 blocks((n + threads.x - 1) / threads.x, (n + threads.y - 1) / threads.y);
    multiply<<<blocks, threads>>>(data, deviceB, deviceC, n);
    checkCuda(cudaGetLastError());

    std::vector<float> result(count);
    checkCuda(cudaMemcpy(result.data(), deviceC, bytes, cudaMemcpyDeviceToHost));
    return result;
}

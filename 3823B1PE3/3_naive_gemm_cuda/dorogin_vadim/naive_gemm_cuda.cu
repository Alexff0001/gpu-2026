#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

using DeviceBuffer = std::unique_ptr<float, decltype(&cudaFree)>;

DeviceBuffer AllocateDevice(std::size_t count) {
    float* buffer = nullptr;
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&buffer), count * sizeof(float)), "cudaMalloc");
    return DeviceBuffer(buffer, &cudaFree);
}

__global__ void NaiveGemmKernel(const float* a, const float* b, float* c, int n) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || column >= n) {
        return;
    }

    const auto row_start = static_cast<std::size_t>(row) * n;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[row_start + k], b[static_cast<std::size_t>(k) * n + column], sum);
    }
    c[row_start + column] = sum;
}

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix order must be nonnegative");
    }
    const auto count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument("Expected two n by n matrices");
    }
    if (count == 0) {
        return {};
    }

    auto device_a = AllocateDevice(count);
    auto device_b = AllocateDevice(count);
    auto device_c = AllocateDevice(count);
    const auto bytes = count * sizeof(float);
    CheckCuda(cudaMemcpy(device_a.get(), a.data(), bytes, cudaMemcpyHostToDevice), "Copy A to GPU");
    CheckCuda(cudaMemcpy(device_b.get(), b.data(), bytes, cudaMemcpyHostToDevice), "Copy B to GPU");

    const dim3 threads(32, 8);
    const dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1);
    NaiveGemmKernel<<<blocks, threads>>>(device_a.get(), device_b.get(), device_c.get(), n);
    CheckCuda(cudaGetLastError(), "Launch naive GEMM");

    std::vector<float> result(count);
    CheckCuda(cudaMemcpy(result.data(), device_c.get(), bytes, cudaMemcpyDeviceToHost), "Copy C from GPU");
    return result;
}

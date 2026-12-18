#include "gelu_cuda.h"

#include <cuda_runtime.h>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace {

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

__host__ __device__ float gelu(float x) {
    constexpr float scale = 0.7978845608f;  // sqrt(2 / pi)
    const float arg = scale * x * (1.0f + 0.044715f * x * x);
    return 0.5f * x * (1.0f + tanhf(arg));
}

__global__ void geluKernel(float* data, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] = gelu(data[i]);
    }
}

}  // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) {
        return {};
    }

    const size_t bytes = input.size() * sizeof(float);
    float* buffer = nullptr;
    checkCuda(cudaMalloc(&buffer, bytes));
    std::unique_ptr<float, decltype(&cudaFree)> device(buffer, cudaFree);
    checkCuda(cudaMemcpy(device.get(), input.data(), bytes, cudaMemcpyHostToDevice));

    constexpr unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((input.size() + threads - 1) / threads);
    geluKernel<<<blocks, threads>>>(device.get(), input.size());
    checkCuda(cudaGetLastError());

    std::vector<float> result(input.size());
    checkCuda(cudaMemcpy(result.data(), device.get(), bytes, cudaMemcpyDeviceToHost));
    return result;
}

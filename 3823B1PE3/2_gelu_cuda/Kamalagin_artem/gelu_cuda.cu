#include "gelu_cuda.h"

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

__global__ void gelu(float* data, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float x = data[i];
        const float t = 1.59576912f * x * (1.0f + 0.044715f * x * x);
        data[i] = x / (1.0f + __expf(-t));
    }
}

}  // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) return {};

    const std::size_t bytes = input.size() * sizeof(float);
    float* data = nullptr;
    checkCuda(cudaMalloc(&data, bytes));
    const std::unique_ptr<float, decltype(&cudaFree)> allocation(data, cudaFree);
    checkCuda(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));

    constexpr unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((input.size() + threads - 1) / threads);
    gelu<<<blocks, threads>>>(data, input.size());
    checkCuda(cudaGetLastError());

    std::vector<float> result(input.size());
    checkCuda(cudaMemcpy(result.data(), data, bytes, cudaMemcpyDeviceToHost));
    return result;
}

#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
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

__global__ void GeluKernel(float* values, std::size_t count) {
    constexpr float scale = 1.5957691216057308f;
    constexpr float cubic = 0.044715f;
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t i = index; i < count; i += stride) {
        const float x = values[i];
        const float z = scale * (x + cubic * x * x * x);
        const float e = expf(-fabsf(z));
        const float numerator = z < 0.0f ? x * e : x;
        values[i] = numerator / (1.0f + e);
    }
}

}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) {
        return {};
    }

    constexpr std::size_t threadsPerBlock = 256;
    constexpr std::size_t maxBlocks = 4096;
    const std::size_t count = input.size();
    const std::size_t bytes = count * sizeof(float);
    const auto blocks = static_cast<unsigned>(std::min((count + threadsPerBlock - 1) / threadsPerBlock,
                                                      maxBlocks));

    float* values = nullptr;
    CheckCuda(cudaMalloc(&values, bytes), "cudaMalloc");
    const std::unique_ptr<float, decltype(&cudaFree)> buffer(values, cudaFree);
    CheckCuda(cudaMemcpy(values, input.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy host to device");
    GeluKernel<<<blocks, threadsPerBlock>>>(values, count);
    CheckCuda(cudaGetLastError(), "GeluKernel launch");

    std::vector<float> output(count);
    CheckCuda(cudaMemcpy(output.data(), values, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy device to host");
    return output;
}

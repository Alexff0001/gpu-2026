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

using DeviceBuffer = std::unique_ptr<float, decltype(&cudaFree)>;

DeviceBuffer AllocateDevice(std::size_t count) {
    float* buffer = nullptr;
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&buffer), count * sizeof(float)), "cudaMalloc");
    return DeviceBuffer(buffer, &cudaFree);
}

constexpr unsigned int kThreads = 256;

__global__ void GeluKernel(float* values, std::size_t count) {
    const auto start = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (auto i = start; i < count; i += stride) {
        const float x = values[i];
        const float z = 0.7978845608028654f * x * fmaf(0.044715f * x, x, 1.0f);
        values[i] = 0.5f * x * (1.0f + tanhf(z));
    }
}

}  // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) {
        return {};
    }

    const auto bytes = input.size() * sizeof(float);
    auto device_values = AllocateDevice(input.size());
    CheckCuda(cudaMemcpy(device_values.get(), input.data(), bytes, cudaMemcpyHostToDevice), "Copy input to GPU");

    const auto blocks = std::min<std::size_t>((input.size() - 1) / kThreads + 1, 65535);
    GeluKernel<<<static_cast<unsigned int>(blocks), kThreads>>>(device_values.get(), input.size());
    CheckCuda(cudaGetLastError(), "Launch GELU");

    std::vector<float> result(input.size());
    CheckCuda(cudaMemcpy(result.data(), device_values.get(), bytes, cudaMemcpyDeviceToHost), "Copy GELU from GPU");
    return result;
}

#include "gelu_cuda.h"
#include <cstddef>
#include <cuda_runtime.h>
#include <stdexcept>

namespace {

void CheckCUDA(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float *data = nullptr;
    std::size_t capacity = 0;

    ~DeviceBuffer() { cudaFree(data); }

    void Reserve(std::size_t count) {
        if (count <= capacity)
            return;
        float *next = nullptr;
        CheckCUDA(cudaMalloc(reinterpret_cast<void **>(&next), count * sizeof(float)));
        cudaFree(data);
        data = next;
        capacity = count;
    }
};

__global__ void GeluKernel(const float *input, float *output, std::size_t size) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) {
        const float x = input[i];
        output[i] = x / (1.0f + expf(-1.5957691216f * x * (1.0f + 0.044715f * x * x)));
    }
}

} // namespace

std::vector<float> GeluCUDA(const std::vector<float> &input) {

    if (input.empty())
        return {};
    // Reuse allocations between the warm-up and measured calls.
    static thread_local DeviceBuffer device_input, device_output;
    device_input.Reserve(input.size());
    device_output.Reserve(input.size());
    const std::size_t bytes = input.size() * sizeof(float);
    CheckCUDA(cudaMemcpy(device_input.data, input.data(), bytes, cudaMemcpyHostToDevice));
    constexpr int threads = 256;
    GeluKernel<<<(input.size() + threads - 1) / threads, threads>>>(
        device_input.data, device_output.data, input.size());
    CheckCUDA(cudaGetLastError());
    std::vector<float> output(input.size());
    // A blocking copy also waits for the kernel and reports execution errors.
    CheckCUDA(cudaMemcpy(output.data(), device_output.data, bytes, cudaMemcpyDeviceToHost));
    return output;
}

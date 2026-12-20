#include "gelu_cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

void CheckCUDA(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float* ptr = nullptr;

    explicit DeviceBuffer(std::size_t bytes) {
        CheckCUDA(cudaMalloc(
            reinterpret_cast<void**>(&ptr), bytes));
    }

    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

__global__ void GeluKernel(const float* input, float* output,
                           std::size_t n) {
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * gridDim.x;

    for (std::size_t i =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x
             + threadIdx.x;
         i < n; i += stride) {
        const float x = input[i];
        const float t =
            0.7978845608f * (x + 0.044715f * x * x * x);

        const float e = expf(-2.0f * fabsf(t));
        output[i] = (t >= 0.0f)
            ? x / (1.0f + e)
            : x * e / (1.0f + e);
    }
}

}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const std::size_t n = input.size();
    if (n == 0) return {};

    const std::size_t bytes = n * sizeof(float);
    DeviceBuffer device_input(bytes);
    DeviceBuffer device_output(bytes);

    CheckCUDA(cudaMemcpy(device_input.ptr, input.data(),
                         bytes, cudaMemcpyHostToDevice));

    constexpr unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>(
        std::min<std::size_t>((n + threads - 1) / threads, 65535));

    GeluKernel<<<blocks, threads>>>(
        device_input.ptr, device_output.ptr, n);

    CheckCUDA(cudaGetLastError());

    std::vector<float> output(n);
    CheckCUDA(cudaMemcpy(output.data(), device_output.ptr,
                         bytes, cudaMemcpyDeviceToHost));

    return output;
}
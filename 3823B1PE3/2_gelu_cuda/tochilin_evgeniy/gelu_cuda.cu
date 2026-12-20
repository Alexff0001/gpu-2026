#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace {

void CheckCUDA(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&data), bytes),
                  "cudaMalloc");
    }

    ~DeviceBuffer() {
        cudaFree(data);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* data = nullptr;
};

__global__ void GeluKernel(float* values, std::size_t count) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        const float x = values[index];
        const float argument = 1.5957691216057307f * x *
                               (1.0f + 0.044715f * x * x);
        // Equivalent to the tanh approximation from the assignment.
        values[index] = x / (1.0f + expf(-argument));
    }
}

} // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) {
        return {};
    }

    const std::size_t bytes = input.size() * sizeof(float);
    DeviceBuffer buffer(bytes);
    CheckCUDA(cudaMemcpy(buffer.data, input.data(), bytes,
                         cudaMemcpyHostToDevice), "Host to device copy");

    constexpr unsigned int threads = 256;
    const unsigned int blocks =
        static_cast<unsigned int>((input.size() - 1) / threads + 1);
    GeluKernel<<<blocks, threads>>>(buffer.data, input.size());
    CheckCUDA(cudaGetLastError(), "GELU kernel launch");

    // Allocate the host result while the GPU processes the device buffer.
    std::vector<float> result(input.size());
    CheckCUDA(cudaMemcpy(result.data(), buffer.data, bytes,
                         cudaMemcpyDeviceToHost), "Device to host copy");
    return result;
}

#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr std::size_t kMaxGridSize = 65535;

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCuda(cudaMalloc(&data_, bytes), "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            (void)cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* get() noexcept {
        return static_cast<float*>(data_);
    }

private:
    void* data_ = nullptr;
};

__global__ void GeluKernel(const float* __restrict__ input,
                           float* __restrict__ output,
                           std::size_t size) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    constexpr float kCubicCoefficient = 0.044715f;
    const std::size_t firstIndex =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * gridDim.x;

    // A grid-stride loop also supports vectors larger than one CUDA grid.
    for (std::size_t i = firstIndex; i < size; i += stride) {
        const float x = input[i];
        const float x3 = x * x * x;
        const float z = kSqrtTwoOverPi *
                        (x + kCubicCoefficient * x3);

        // 0.5 * x * (1 + tanh(z)) == x / (1 + exp(-2*z)).
        output[i] = x / (1.0f + expf(-2.0f * z));
    }
}

} // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) {
        return {};
    }

    const std::size_t size = input.size();
    constexpr std::size_t kBytesPerElement = sizeof(float);

    // One contiguous device allocation stores both input and output buffers.
    if (size > std::numeric_limits<std::size_t>::max() /
                   (2 * kBytesPerElement)) {
        throw std::length_error("GeluCUDA: input is too large");
    }

    const std::size_t bytesPerVector = size * kBytesPerElement;
    std::vector<float> output(size);

    DeviceBuffer deviceStorage(2 * bytesPerVector);
    float* deviceInput = deviceStorage.get();
    float* deviceOutput = deviceInput + size;

    CheckCuda(cudaMemcpy(deviceInput,
                         input.data(),
                         bytesPerVector,
                         cudaMemcpyHostToDevice),
              "cudaMemcpy host-to-device");

    const std::size_t requiredBlocks =
        1 + (size - 1) / static_cast<std::size_t>(kThreadsPerBlock);
    const std::size_t blockCount =
        std::min(requiredBlocks, kMaxGridSize);

    GeluKernel<<<static_cast<unsigned int>(blockCount), kThreadsPerBlock>>>(
        deviceInput, deviceOutput, size);
    CheckCuda(cudaGetLastError(), "GeluKernel launch");

    // This copy also waits for the kernel in the default CUDA stream to finish.
    CheckCuda(cudaMemcpy(output.data(),
                         deviceOutput,
                         bytesPerVector,
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy device-to-host");

    return output;
}

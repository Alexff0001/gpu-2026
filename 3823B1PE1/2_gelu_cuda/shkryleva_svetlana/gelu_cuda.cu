#include "gelu_cuda.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 65535;

__device__ __forceinline__ float fast_tanh(float z) {
    if (z > 10.0f) {
        return 1.0f;
    }

    if (z < -10.0f) {
        return -1.0f;
    }

    const float e = expf(2.0f * z);
    return 1.0f - 2.0f / (e + 1.0f);
}

__device__ __forceinline__ float gelu_scalar(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kAlpha = 0.044715f;

    const float x3 = x * x * x;
    const float z = kSqrt2OverPi * (x + kAlpha * x3);

    return 0.5f * x * (1.0f + fast_tanh(z));
}

__global__ void gelu_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    std::size_t n) {

    const std::size_t threadId =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t i = threadId; i < n; i += stride) {
        output[i] = gelu_scalar(input[i]);
    }
}

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    void ensure(std::size_t n) {
        if (n <= capacity_) {
            return;
        }

        float* newPtr = nullptr;

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&newPtr),
                n * sizeof(float)),
            "cudaMalloc");

        if (ptr_ != nullptr) {
            const cudaError_t error = cudaFree(ptr_);

            if (error != cudaSuccess) {
                cudaFree(newPtr);
                check_cuda(error, "cudaFree");
            }
        }

        ptr_ = newPtr;
        capacity_ = n;
    }

    float* get() const {
        return ptr_;
    }

private:
    float* ptr_ = nullptr;
    std::size_t capacity_ = 0;
};

}  // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const std::size_t n = input.size();

    if (n == 0) {
        return {};
    }

    std::vector<float> output(n);

    static std::mutex bufferMutex;
    static DeviceBuffer deviceInput;
    static DeviceBuffer deviceOutput;

    const std::lock_guard<std::mutex> lock(bufferMutex);

    deviceInput.ensure(n);
    deviceOutput.ensure(n);

    const std::size_t bytes = n * sizeof(float);

    check_cuda(
        cudaMemcpy(
            deviceInput.get(),
            input.data(),
            bytes,
            cudaMemcpyHostToDevice),
        "cudaMemcpy HostToDevice");

    const std::size_t requiredBlocks =
        (n + kThreads - 1) / kThreads;

    const int blocks = static_cast<int>(
        std::min(requiredBlocks, static_cast<std::size_t>(kMaxBlocks)));

    gelu_kernel<<<blocks, kThreads>>>(
        deviceInput.get(),
        deviceOutput.get(),
        n);

    check_cuda(cudaGetLastError(), "gelu_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    check_cuda(
        cudaMemcpy(
            output.data(),
            deviceOutput.get(),
            bytes,
            cudaMemcpyDeviceToHost),
        "cudaMemcpy DeviceToHost");

    return output;
}

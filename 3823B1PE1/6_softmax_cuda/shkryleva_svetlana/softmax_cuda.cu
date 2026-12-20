#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

constexpr int kThreads = 256;

void Check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(what) + ": " + cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (device_ != nullptr) {
            cudaFree(device_);
        }
    }

    void Ensure(std::size_t size) {
        if (size <= capacity_) {
            return;
        }

        float* new_device = nullptr;

        Check(
            cudaMalloc(
                reinterpret_cast<void**>(&new_device),
                size * sizeof(float)),
            "cudaMalloc");

        if (device_ != nullptr) {
            const cudaError_t status = cudaFree(device_);

            if (status != cudaSuccess) {
                cudaFree(new_device);
                Check(status, "cudaFree");
            }
        }

        device_ = new_device;
        capacity_ = size;
    }

    float* Get() const {
        return device_;
    }

private:
    float* device_ = nullptr;
    std::size_t capacity_ = 0;
};

template <bool IsMax>
__device__ float BlockReduce(float value, float* shared) {
    shared[threadIdx.x] = value;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            const float other = shared[threadIdx.x + stride];

            if constexpr (IsMax) {
                shared[threadIdx.x] =
                    fmaxf(shared[threadIdx.x], other);
            } else {
                shared[threadIdx.x] += other;
            }
        }

        __syncthreads();
    }

    const float result = shared[0];
    __syncthreads();

    return result;
}

__global__ void SoftmaxKernel(
    float* data,
    std::size_t row_size) {

    __shared__ float shared[kThreads];

    float* row =
        data + static_cast<std::size_t>(blockIdx.x) * row_size;

    // Этап 1. Находим максимум строки.
    float local_max = -CUDART_INF_F;

    for (std::size_t i = threadIdx.x;
         i < row_size;
         i += kThreads) {

        local_max = fmaxf(local_max, row[i]);
    }

    const float row_max =
        BlockReduce<true>(local_max, shared);

    float local_sum = 0.0f;

    for (std::size_t i = threadIdx.x;
         i < row_size;
         i += kThreads) {

        const float value = __expf(row[i] - row_max);

        row[i] = value;
        local_sum += value;
    }

    const float row_sum =
        BlockReduce<false>(local_sum, shared);

    const float inv_sum = 1.0f / row_sum;

    for (std::size_t i = threadIdx.x;
         i < row_size;
         i += kThreads) {

        row[i] *= inv_sum;
    }
}

}  // namespace

std::vector<float> SoftmaxCUDA(
    const std::vector<float>& input,
    int row_count) {

    const std::size_t size = input.size();

    if (row_count <= 0) {
        throw std::invalid_argument(
            "Row count must be positive");
    }

    if (size == 0) {
        return {};
    }

    const std::size_t rows =
        static_cast<std::size_t>(row_count);

    if (rows > size || size % rows != 0) {
        throw std::invalid_argument(
            "Invalid matrix dimensions");
    }

    if (size >
        std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::overflow_error(
            "Matrix size is too large");
    }

    const std::size_t row_size = size / rows;
    const std::size_t bytes = size * sizeof(float);

    std::vector<float> output(size);

    static std::mutex mutex;
    static DeviceBuffer device_buffer;

    const std::lock_guard<std::mutex> lock(mutex);

    device_buffer.Ensure(size);

    float* device = device_buffer.Get();

    Check(
        cudaMemcpy(
            device,
            input.data(),
            bytes,
            cudaMemcpyHostToDevice),
        "cudaMemcpy H2D");

    SoftmaxKernel<<<row_count, kThreads>>>(
        device,
        row_size);

    Check(
        cudaGetLastError(),
        "SoftmaxKernel launch");

    Check(
        cudaDeviceSynchronize(),
        "cudaDeviceSynchronize");

    Check(
        cudaMemcpy(
            output.data(),
            device,
            bytes,
            cudaMemcpyDeviceToHost),
        "cudaMemcpy D2H");

    return output;
}

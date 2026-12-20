#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

    inline void CheckCuda(cudaError_t status, const char* operation) {
        if (status != cudaSuccess) {
            throw std::runtime_error(
                std::string(operation) + ": " + cudaGetErrorString(status));
        }
    }

    class DeviceBuffer {
    public:
        explicit DeviceBuffer(std::size_t bytes) {
            CheckCuda(cudaMalloc(&ptr_, bytes), "cudaMalloc");
        }

        ~DeviceBuffer() {
            if (ptr_ != nullptr) {
                cudaFree(ptr_);
            }
        }

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        float* get() const { return static_cast<float*>(ptr_); }

    private:
        void* ptr_ = nullptr;
    };

    __device__ __forceinline__ float WarpReduceMax(float value) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
        }
        return value;
    }

    __device__ __forceinline__ float WarpReduceSum(float value) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        return value;
    }
    __global__ void SoftmaxRowsKernel(
        const float* __restrict__ input,
        float* __restrict__ output,
        std::size_t row_size) {

        __shared__ float warp_values[32];

        const unsigned int tid = threadIdx.x;
        const unsigned int lane = tid & 31u;
        const unsigned int warp = tid >> 5;
        const unsigned int warp_count = blockDim.x >> 5;

        const std::size_t row = static_cast<std::size_t>(blockIdx.x);
        const std::size_t row_offset = row * row_size;
        float local_max = -INFINITY;
        for (std::size_t col = tid; col < row_size; col += blockDim.x) {
            local_max = fmaxf(local_max, input[row_offset + col]);
        }

        local_max = WarpReduceMax(local_max);
        if (lane == 0) {
            warp_values[warp] = local_max;
        }
        __syncthreads();

        if (warp == 0) {
            float value = (lane < warp_count) ? warp_values[lane] : -INFINITY;
            value = WarpReduceMax(value);
            if (lane == 0) {
                warp_values[0] = value;
            }
        }
        __syncthreads();
        const float row_max = warp_values[0];
        float local_sum = 0.0f;
        for (std::size_t col = tid; col < row_size; col += blockDim.x) {
            local_sum += __expf(input[row_offset + col] - row_max);
        }

        local_sum = WarpReduceSum(local_sum);
        if (lane == 0) {
            warp_values[warp] = local_sum;
        }
        __syncthreads();

        if (warp == 0) {
            float value = (lane < warp_count) ? warp_values[lane] : 0.0f;
            value = WarpReduceSum(value);
            if (lane == 0) {
                warp_values[0] = value;
            }
        }
        __syncthreads();
        const float denominator = warp_values[0];
        const float inv_denominator = 1.0f / denominator;
        for (std::size_t col = tid; col < row_size; col += blockDim.x) {
            output[row_offset + col] =
                __expf(input[row_offset + col] - row_max) * inv_denominator;
        }
    }

    unsigned int ChooseBlockSize(std::size_t row_size) {
        if (row_size <= 32) {
            return 32;
        }
        if (row_size >= 256) {
            return 256;
        }

        unsigned int threads = 32;
        while (threads < row_size) {
            threads <<= 1;
        }
        return threads;
    }

} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0) {
        throw std::invalid_argument("row_count must be positive");
    }

    if (input.empty()) {
        return {};
    }

    if (input.size() % static_cast<std::size_t>(row_count) != 0) {
        throw std::invalid_argument(
            "input size must be divisible by row_count");
    }

    const std::size_t row_size =
        input.size() / static_cast<std::size_t>(row_count);
    if (row_size == 0) {
        return {};
    }

    std::vector<float> output(input.size());
    const std::size_t bytes = input.size() * sizeof(float);

    DeviceBuffer device_input(bytes);
    DeviceBuffer device_output(bytes);

    CheckCuda(
        cudaMemcpy(device_input.get(), input.data(), bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(input H2D)");

    const unsigned int threads = ChooseBlockSize(row_size);
    SoftmaxRowsKernel <<<static_cast<unsigned int>(row_count), threads >>> (
        device_input.get(), device_output.get(), row_size);
    CheckCuda(cudaGetLastError(), "SoftmaxRowsKernel launch");
    CheckCuda(
        cudaMemcpy(output.data(), device_output.get(), bytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy(output D2H)");

    return output;
}

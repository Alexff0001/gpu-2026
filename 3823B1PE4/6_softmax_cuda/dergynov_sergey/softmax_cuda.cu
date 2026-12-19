#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstddef>
#include <future>
#include <stdexcept>

namespace {

constexpr int threads = 256;
constexpr int warps = threads / 32;

void CheckCUDA(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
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

template<bool Max>
__device__ float WarpReduce(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(
            0xffffffffu, value, offset);

        if constexpr (Max)
            value = fmaxf(value, other);
        else
            value += other;
    }
    return value;
}

template<bool Max>
__device__ float BlockReduce(float value) {
    __shared__ float partial[warps];

    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    value = WarpReduce<Max>(value);

    if (lane == 0)
        partial[warp] = value;

    __syncthreads();

    if (warp == 0) {
        float identity = Max ? -CUDART_INF_F : 0.0f;
        float v = lane < warps ? partial[lane] : identity;

        v = WarpReduce<Max>(v);

        if (lane == 0)
            partial[0] = v;
    }

    __syncthreads();

    float result = partial[0];

    __syncthreads();

    return result;
}

__global__ void SoftmaxKernel(
    const float* input, float* output,
    std::size_t row_size) {

    const std::size_t base =
        std::size_t(blockIdx.x) * row_size;

    float local_max = -CUDART_INF_F;

    for (std::size_t i = threadIdx.x;
         i < row_size; i += blockDim.x) {
        local_max = fmaxf(local_max, input[base + i]);
    }

    float row_max = BlockReduce<true>(local_max);
    float local_sum = 0.0f;

    for (std::size_t i = threadIdx.x;
         i < row_size; i += blockDim.x) {
        float value = expf(input[base + i] - row_max);
        output[base + i] = value;
        local_sum += value;
    }

    float inv_sum = 1.0f / BlockReduce<false>(local_sum);

    for (std::size_t i = threadIdx.x;
         i < row_size; i += blockDim.x) {
        output[base + i] *= inv_sum;
    }
}

}

std::vector<float> SoftmaxCUDA(
    const std::vector<float>& input,
    int row_count) {

    if (row_count <= 0 ||
        input.size() % std::size_t(row_count) != 0)
        throw std::invalid_argument("Invalid matrix shape");

    if (input.empty()) return {};

    std::size_t row_size = input.size() / row_count;
    std::size_t bytes = input.size() * sizeof(float);

    DeviceBuffer data(bytes);

    int device = 0;
    CheckCUDA(cudaGetDevice(&device));

    auto copy = std::async(std::launch::async, [&]() {
        CheckCUDA(cudaSetDevice(device));
        CheckCUDA(cudaMemcpy(data.ptr, input.data(), bytes,
                             cudaMemcpyHostToDevice));
    });

    std::vector<float> output(input.size());
    copy.get();

    SoftmaxKernel<<<row_count, threads>>>(
        data.ptr, data.ptr, row_size);

    CheckCUDA(cudaGetLastError());



    CheckCUDA(cudaMemcpy(output.data(), data.ptr, bytes,
                         cudaMemcpyDeviceToHost));

    return output;
}
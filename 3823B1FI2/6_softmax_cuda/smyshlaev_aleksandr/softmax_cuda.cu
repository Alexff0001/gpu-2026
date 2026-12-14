#include "softmax_cuda.h"
#include <cstddef>
#include <cuda_runtime.h>
#include <math_constants.h>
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

constexpr int kThreads = 256;

__global__ void SoftmaxKernel(const float *input, float *output, std::size_t width) {
    __shared__ float scratch[kThreads];
    const int tid = threadIdx.x;
    const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * width;
    float maximum = -CUDART_INF_F;
    for (std::size_t col = tid; col < width; col += blockDim.x) {
        maximum = fmaxf(maximum, input[offset + col]);
    }
    scratch[tid] = maximum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (tid < step)
            scratch[tid] = fmaxf(scratch[tid], scratch[tid + step]);
        __syncthreads();
    }
    maximum = scratch[0];
    // All threads must read the maximum before scratch is reused for the sum.
    __syncthreads();
    float sum = 0.0f;
    for (std::size_t col = tid; col < width; col += blockDim.x) {
        const float value = expf(input[offset + col] - maximum);
        output[offset + col] = value;
        sum += value;
    }
    scratch[tid] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (tid < step)
            scratch[tid] += scratch[tid + step];
        __syncthreads();
    }
    const float inverse_sum = 1.0f / scratch[0];
    for (std::size_t col = tid; col < width; col += blockDim.x) {
        output[offset + col] *= inverse_sum;
    }
}

} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float> &input, int row_count) {

    if (row_count <= 0 || input.size() % row_count != 0) {
        throw std::invalid_argument("Expected a positive row_count dividing input.size()");
    }
    if (input.empty())
        return {};
    static thread_local DeviceBuffer device_input, device_output;
    device_input.Reserve(input.size());
    device_output.Reserve(input.size());
    const std::size_t bytes = input.size() * sizeof(float);
    CheckCUDA(cudaMemcpy(device_input.data, input.data(), bytes, cudaMemcpyHostToDevice));
    SoftmaxKernel<<<row_count, kThreads>>>(device_input.data, device_output.data,
                                           input.size() / row_count);
    CheckCUDA(cudaGetLastError());
    std::vector<float> output(input.size());
    CheckCUDA(cudaMemcpy(output.data(), device_output.data, bytes, cudaMemcpyDeviceToHost));
    return output;
}

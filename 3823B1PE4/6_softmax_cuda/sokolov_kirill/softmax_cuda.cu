#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <stdexcept>

namespace {

void Check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float* data = nullptr;
    std::size_t capacity = 0;
    int device = -1;

    ~DeviceBuffer() {
        if (data) {
            cudaFree(data);
        }
    }

    void Reserve(std::size_t count) {
        int current;
        Check(cudaGetDevice(&current));
        if (device == current && count <= capacity) {
            return;
        }
        if (data) {
            Check(cudaFree(data));
            data = nullptr;
            capacity = 0;
        }
        Check(cudaMalloc(&data, count * sizeof(float)));
        device = current;
        capacity = count;
    }
};

constexpr unsigned row_threads = 256;

template <bool Maximum>
__device__ float ReduceRow(float value, float* scratch) {
    const unsigned lane = threadIdx.x;
    scratch[lane] = value;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            const float other = scratch[lane + stride];
            value = Maximum ? fmaxf(value, other) : value + other;
            scratch[lane] = value;
        }
        __syncthreads();
    }
    return scratch[0];
}

__global__ void SoftmaxRows(float* data, std::size_t columns) {
    __shared__ float maxima[row_threads];
    __shared__ float sums[row_threads];

    float* const row = data + std::size_t(blockIdx.x) * columns;
    const unsigned lane = threadIdx.x;
    float maximum = -CUDART_INF_F;
    for (std::size_t col = lane; col < columns; col += blockDim.x) {
        maximum = fmaxf(maximum, row[col]);
    }
    const float row_max = ReduceRow<true>(maximum, maxima);

    float sum = 0.0f;
    for (std::size_t col = lane; col < columns; col += blockDim.x) {
        const float value = __expf(row[col] - row_max);
        row[col] = value;
        sum += value;
    }
    const float inv_sum = 1.0f / ReduceRow<false>(sum, sums);

    for (std::size_t col = lane; col < columns; col += blockDim.x) {
        row[col] *= inv_sum;
    }
}

}

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty()) {
        return {};
    }
    if (row_count <= 0 || input.size() % row_count != 0) {
        throw std::invalid_argument("Invalid row count");
    }

    const std::size_t bytes = input.size() * sizeof(float);
    const std::size_t columns = input.size() / row_count;
    thread_local DeviceBuffer buffer;
    buffer.Reserve(input.size());
    Check(cudaMemcpy(buffer.data, input.data(), bytes, cudaMemcpyHostToDevice));

    const unsigned threads = columns <= 32 ? 32 : row_threads;
    SoftmaxRows<<<row_count, threads>>>(buffer.data, columns);
    Check(cudaGetLastError());

    std::vector<float> output(input.size());
    Check(cudaMemcpy(output.data(), buffer.data, bytes, cudaMemcpyDeviceToHost));
    return output;
}

#include "softmax_cuda.h"
#include <math_constants.h>

#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>

namespace {
void Check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer {
    explicit DeviceBuffer(std::size_t bytes) { Check(cudaMalloc(&data, bytes)); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    float* data = nullptr;
};
}

namespace {
constexpr unsigned Threads = 256;

__global__ void NormalizeRows(float* matrix, std::size_t width) {
    __shared__ float partial[Threads];
    unsigned lane = threadIdx.x;
    float* row = matrix + blockIdx.x * width;
    float maximum = -CUDART_INF_F;
    for (std::size_t col = lane; col < width; col += Threads)
        maximum = fmaxf(maximum, row[col]);
    partial[lane] = maximum;
    __syncthreads();
    for (unsigned stride = Threads / 2; stride; stride /= 2) {
        if (lane < stride) partial[lane] = fmaxf(partial[lane], partial[lane + stride]);
        __syncthreads();
    }
    maximum = partial[0];
    __syncthreads();
    float sum = 0;
    for (std::size_t col = lane; col < width; col += Threads) {
        float value = expf(row[col] - maximum);
        row[col] = value;
        sum += value;
    }
    partial[lane] = sum;
    __syncthreads();
    for (unsigned stride = Threads / 2; stride; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    for (std::size_t col = lane; col < width; col += Threads) row[col] /= partial[0];
}
}

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty()) return {};
    if (row_count <= 0 || input.size() % row_count != 0)
        throw std::invalid_argument("Invalid row count");
    auto bytes = input.size() * sizeof(float);
    DeviceBuffer matrix(bytes);
    Check(cudaMemcpy(matrix.data, input.data(), bytes, cudaMemcpyHostToDevice));
    NormalizeRows<<<row_count, Threads>>>(matrix.data, input.size() / row_count);
    Check(cudaGetLastError());
    std::vector<float> output(input.size());
    Check(cudaMemcpy(output.data(), matrix.data, bytes, cudaMemcpyDeviceToHost));
    return output;
}

#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstddef>
#include <memory>
#include <stdexcept>

namespace {

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

constexpr unsigned maxThreads = 256;

__global__ void softmaxRows(float* data, std::size_t width) {
    __shared__ float partialMax[maxThreads];
    __shared__ float partialSum[maxThreads];
    const unsigned lane = threadIdx.x;
    float* row = data + static_cast<std::size_t>(blockIdx.x) * width;

    float maximum = -CUDART_INF_F;
    for (std::size_t col = lane; col < width; col += blockDim.x) {
        maximum = fmaxf(maximum, row[col]);
    }
    partialMax[lane] = maximum;
    __syncthreads();
    for (unsigned step = blockDim.x / 2; step > 0; step /= 2) {
        if (lane < step) partialMax[lane] = fmaxf(partialMax[lane], partialMax[lane + step]);
        __syncthreads();
    }

    float sum = 0.0f;
    for (std::size_t col = lane; col < width; col += blockDim.x) {
        const float value = __expf(row[col] - partialMax[0]);
        row[col] = value;
        sum += value;
    }
    partialSum[lane] = sum;
    __syncthreads();
    for (unsigned step = blockDim.x / 2; step > 0; step /= 2) {
        if (lane < step) partialSum[lane] += partialSum[lane + step];
        __syncthreads();
    }

    const float invSum = 1.0f / partialSum[0];
    for (std::size_t col = lane; col < width; col += blockDim.x) {
        row[col] *= invSum;
    }
}

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty()) return {};
    if (row_count <= 0 || input.size() % row_count != 0) {
        throw std::invalid_argument("Invalid row count for softmax");
    }
    const std::size_t width = input.size() / row_count;
    const std::size_t bytes = input.size() * sizeof(float);
    float* data = nullptr;
    checkCuda(cudaMalloc(&data, bytes));
    const std::unique_ptr<float, decltype(&cudaFree)> allocation(data, cudaFree);
    checkCuda(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));

    unsigned threads = 1;
    while (threads < width && threads < maxThreads) threads *= 2;
    softmaxRows<<<row_count, threads>>>(data, width);
    checkCuda(cudaGetLastError());

    std::vector<float> result(input.size());
    checkCuda(cudaMemcpy(result.data(), data, bytes, cudaMemcpyDeviceToHost));
    return result;
}

#include "softmax_cuda.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <memory>
#include <stdexcept>

namespace {
constexpr int threads = 256;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<bool maximum>
__device__ float reduceRow(float value, float* scratch) {
    const int t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (int step = threads / 2; step; step /= 2) {
        if (t < step) {
            const float other = scratch[t + step];
            scratch[t] = maximum ? fmaxf(scratch[t], other) : scratch[t] + other;
        }
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();  // All threads must read the result before reuse.
    return result;
}

__global__ void softmaxRows(float* data, size_t width) {
    __shared__ float scratch[threads];
    float* row = data + blockIdx.x * width;
    float peak = -FLT_MAX;
    for (size_t i = threadIdx.x; i < width; i += threads)
        peak = fmaxf(peak, row[i]);
    peak = reduceRow<true>(peak, scratch);

    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < width; i += threads) {
        const float e = expf(row[i] - peak);
        row[i] = e;
        sum += e;
    }
    const float scale = 1.0f / reduceRow<false>(sum, scratch);
    for (size_t i = threadIdx.x; i < width; i += threads)
        row[i] *= scale;
}
}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty()) return {};
    if (row_count <= 0 || input.size() % row_count != 0)
        throw std::invalid_argument("Invalid row count");

    const size_t bytes = input.size() * sizeof(float);
    float* buffer = nullptr;
    check(cudaMalloc(&buffer, bytes));
    std::unique_ptr<float, decltype(&cudaFree)> data(buffer, cudaFree);
    check(cudaMemcpy(data.get(), input.data(), bytes, cudaMemcpyHostToDevice));
    softmaxRows<<<row_count, threads>>>(data.get(), input.size() / row_count);
    check(cudaGetLastError());
    std::vector<float> result(input.size());
    check(cudaMemcpy(result.data(), data.get(), bytes, cudaMemcpyDeviceToHost));
    return result;
}

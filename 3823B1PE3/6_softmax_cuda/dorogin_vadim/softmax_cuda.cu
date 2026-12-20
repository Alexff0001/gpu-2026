#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

using DeviceBuffer = std::unique_ptr<float, decltype(&cudaFree)>;

DeviceBuffer AllocateDevice(std::size_t count) {
    float* buffer = nullptr;
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&buffer), count * sizeof(float)), "cudaMalloc");
    return DeviceBuffer(buffer, &cudaFree);
}

constexpr int kThreads = 256;

__global__ void SoftmaxRows(float* values, std::size_t columns) {
    __shared__ float partial[kThreads];
    const unsigned int lane = threadIdx.x;
    float* row = values + static_cast<std::size_t>(blockIdx.x) * columns;

    float maximum = -CUDART_INF_F;
    for (std::size_t column = lane; column < columns; column += kThreads) {
        maximum = fmaxf(maximum, row[column]);
    }
    partial[lane] = maximum;
    __syncthreads();
    for (int step = kThreads / 2; step > 0; step /= 2) {
        if (lane < static_cast<unsigned int>(step)) {
            partial[lane] = fmaxf(partial[lane], partial[lane + step]);
        }
        __syncthreads();
    }
    maximum = partial[0];
    __syncthreads();

    float sum = 0.0f;
    for (std::size_t column = lane; column < columns; column += kThreads) {
        const float value = expf(row[column] - maximum);
        row[column] = value;
        sum += value;
    }
    partial[lane] = sum;
    __syncthreads();
    for (int step = kThreads / 2; step > 0; step /= 2) {
        if (lane < static_cast<unsigned int>(step)) {
            partial[lane] += partial[lane + step];
        }
        __syncthreads();
    }

    const float inverse_sum = 1.0f / partial[0];
    for (std::size_t column = lane; column < columns; column += kThreads) {
        row[column] *= inverse_sum;
    }
}

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty()) {
        return {};
    }
    if (row_count <= 0 || input.size() % row_count != 0) {
        throw std::invalid_argument("Input must divide into equally sized rows");
    }

    const auto bytes = input.size() * sizeof(float);
    auto device_values = AllocateDevice(input.size());
    CheckCuda(cudaMemcpy(device_values.get(), input.data(), bytes, cudaMemcpyHostToDevice), "Copy input to GPU");

    SoftmaxRows<<<row_count, kThreads>>>(device_values.get(), input.size() / row_count);
    CheckCuda(cudaGetLastError(), "Launch row-wise softmax");

    std::vector<float> result(input.size());
    CheckCuda(cudaMemcpy(result.data(), device_values.get(), bytes, cudaMemcpyDeviceToHost), "Copy softmax from GPU");
    return result;
}

#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace {

void CheckCUDA(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&data), bytes),
                  "Allocate softmax buffer");
    }

    ~DeviceBuffer() {
        cudaFree(data);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* data = nullptr;
};

constexpr int block_size = 256;

__global__ void SoftmaxRows(float* matrix, std::size_t columns) {
    __shared__ float scratch[block_size];
    const unsigned int thread = threadIdx.x;
    float* row = matrix + static_cast<std::size_t>(blockIdx.x) * columns;

    float maximum = -CUDART_INF_F;
    for (std::size_t column = thread; column < columns; column += block_size) {
        maximum = fmaxf(maximum, row[column]);
    }
    scratch[thread] = maximum;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (thread < stride) {
            scratch[thread] = fmaxf(scratch[thread], scratch[thread + stride]);
        }
        __syncthreads();
    }

    const float row_maximum = scratch[0];
    // Every thread must read the maximum before scratch is reused for sums.
    __syncthreads();
    float sum = 0.0f;
    for (std::size_t column = thread; column < columns; column += block_size) {
        const float value = expf(row[column] - row_maximum);
        row[column] = value;
        sum += value;
    }
    scratch[thread] = sum;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (thread < stride) {
            scratch[thread] += scratch[thread + stride];
        }
        __syncthreads();
    }

    const float inverse_sum = 1.0f / scratch[0];
    for (std::size_t column = thread; column < columns; column += block_size) {
        row[column] *= inverse_sum;
    }
}

} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0) {
        throw std::invalid_argument("Row count must be positive");
    }
    if (input.size() % static_cast<std::size_t>(row_count) != 0) {
        throw std::invalid_argument("Input size must be divisible by row count");
    }
    if (input.empty()) {
        return {};
    }

    const std::size_t bytes = input.size() * sizeof(float);
    const std::size_t columns = input.size() / row_count;
    DeviceBuffer buffer(bytes);
    CheckCUDA(cudaMemcpy(buffer.data, input.data(), bytes, cudaMemcpyHostToDevice),
              "Copy softmax input");

    SoftmaxRows<<<row_count, block_size>>>(buffer.data, columns);
    CheckCUDA(cudaGetLastError(), "Softmax kernel launch");

    std::vector<float> result(input.size());
    CheckCUDA(cudaMemcpy(result.data(), buffer.data, bytes, cudaMemcpyDeviceToHost),
              "Copy softmax result");
    return result;
}

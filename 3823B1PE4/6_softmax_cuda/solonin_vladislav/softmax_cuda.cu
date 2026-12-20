#include "softmax_cuda.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>

namespace {
void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : bytes_(count * sizeof(float)) {
        check_cuda(cudaMalloc(&data_, bytes_));
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* data() const { return data_; }
    void upload(const std::vector<float>& source) const {
        check_cuda(cudaMemcpy(data_, source.data(), bytes_, cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& destination) const {
        check_cuda(cudaMemcpy(destination.data(), data_, bytes_, cudaMemcpyDeviceToHost));
    }
private:
    float* data_ = nullptr;
    std::size_t bytes_;
};

constexpr unsigned Threads = 256;

__global__ void softmax(float* values, std::size_t columns) {
    __shared__ float partial[Threads];
    const unsigned lane = threadIdx.x;
    float* row = values + std::size_t(blockIdx.x) * columns;

    float maximum = -CUDART_INF_F;
    for (std::size_t i = lane; i < columns; i += Threads) {
        maximum = fmaxf(maximum, row[i]);
    }
    partial[lane] = maximum;
    __syncthreads();
    for (unsigned stride = Threads / 2; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] = fmaxf(partial[lane], partial[lane + stride]);
        __syncthreads();
    }

    maximum = partial[0];
    __syncthreads(); // All threads must read the maximum before reusing shared memory.
    float sum = 0.0f;
    for (std::size_t i = lane; i < columns; i += Threads) {
        const float value = __expf(row[i] - maximum);
        row[i] = value;
        sum += value;
    }
    partial[lane] = sum;
    __syncthreads();
    for (unsigned stride = Threads / 2; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }

    const float inverse_sum = 1.0f / partial[0];
    for (std::size_t i = lane; i < columns; i += Threads) row[i] *= inverse_sum;
}
} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty() && row_count == 0) return {};
    if (row_count <= 0 || input.size() % row_count != 0) {
        throw std::invalid_argument("Invalid number of rows");
    }
    if (input.empty()) return {};

    std::vector<float> output(input.size());
    DeviceBuffer values(input.size());
    values.upload(input);
    softmax<<<row_count, Threads>>>(values.data(), input.size() / row_count);
    check_cuda(cudaGetLastError());
    values.download(output);
    return output;
}

#include "gelu_cuda.h"
#include <cuda_runtime.h>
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

__global__ void gelu(float* values, std::size_t count) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < count) {
        const float x = values[i];
        const float z = 1.5957691216f * x * fmaf(0.044715f * x, x, 1.0f);
        const float e = __expf(-fabsf(z));
        values[i] = x * (z >= 0.0f ? 1.0f : e) / (1.0f + e);
    }
}
} // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) return {};
    std::vector<float> output(input.size());
    DeviceBuffer values(input.size());
    values.upload(input);
    gelu<<<(input.size() - 1) / Threads + 1, Threads>>>(values.data(), input.size());
    check_cuda(cudaGetLastError());
    values.download(output);
    return output;
}

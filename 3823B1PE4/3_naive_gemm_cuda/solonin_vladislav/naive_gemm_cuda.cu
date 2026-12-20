#include "naive_gemm_cuda.h"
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

__global__ void multiply(const float* a, const float* b, float* c, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;

    const std::size_t offset = std::size_t(row) * n;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[offset + k], b[std::size_t(k) * n + col], sum);
    }
    c[offset + col] = sum;
}
} // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b, int n) {
    if (n < 0) throw std::invalid_argument("Negative matrix size");
    const auto count = std::size_t(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument("Both matrices must have n*n elements");
    }
    if (count == 0) return {};

    std::vector<float> output(count);
    DeviceBuffer left(count);
    DeviceBuffer right(count);
    DeviceBuffer result(count);
    left.upload(a);
    right.upload(b);
    const dim3 block(32, 8);
    const dim3 grid((n - 1) / block.x + 1, (n - 1) / block.y + 1);
    multiply<<<grid, block>>>(left.data(), right.data(), result.data(), n);
    check_cuda(cudaGetLastError());
    result.download(output);
    return output;
}

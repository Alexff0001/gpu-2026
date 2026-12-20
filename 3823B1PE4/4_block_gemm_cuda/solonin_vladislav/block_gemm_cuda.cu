#include "block_gemm_cuda.h"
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

constexpr int Tile = 16;

__global__ void multiply(const float* a, const float* b, float* c, int n) {
    __shared__ float left[Tile][Tile];
    __shared__ float right[Tile][Tile];
    __shared__ float output[Tile][Tile];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int col = blockIdx.x * Tile + x;
    const int row = blockIdx.y * Tile + y;
    const std::size_t offset = std::size_t(row) * n;

    output[y][x] = 0.0f;
    for (int start = 0; start < n; start += Tile) {
        left[y][x] = row < n && start + x < n ? a[offset + start + x] : 0.0f;
        right[y][x] = col < n && start + y < n
            ? b[std::size_t(start + y) * n + col] : 0.0f;
        __syncthreads();

        float sum = output[y][x];
        #pragma unroll
        for (int k = 0; k < Tile; ++k) {
            sum = fmaf(left[y][k], right[k][x], sum);
        }
        output[y][x] = sum;
        __syncthreads();
    }
    if (row < n && col < n) c[offset + col] = output[y][x];
}
} // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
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
    const dim3 block(Tile, Tile);
    const dim3 grid((n - 1) / Tile + 1, (n - 1) / Tile + 1);
    multiply<<<grid, block>>>(left.data(), right.data(), result.data(), n);
    check_cuda(cudaGetLastError());
    result.download(output);
    return output;
}

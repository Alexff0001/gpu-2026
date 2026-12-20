#include "block_gemm_cuda.h"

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
constexpr int Tile = 16;

__global__ void Multiply(const float* a, const float* b, float* result, int n) {
    __shared__ float left[Tile][Tile];
    __shared__ float right[Tile][Tile];
    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * Tile + y;
    int col = blockIdx.x * Tile + x;
    float sum = 0;
    for (int start = 0; start < n; start += Tile) {
        left[y][x] = row < n && start + x < n ? a[std::size_t(row) * n + start + x] : 0;
        right[y][x] = start + y < n && col < n ? b[std::size_t(start + y) * n + col] : 0;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < Tile; ++k) sum = fmaf(left[y][k], right[k][x], sum);
        __syncthreads();
    }
    if (row < n && col < n) result[std::size_t(row) * n + col] = sum;
}
}

std::vector<float> BlockGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0 || a.size() != std::size_t(n) * n || a.size() != b.size())
        throw std::invalid_argument("Invalid matrix dimensions");
    if (n == 0) return {};
    std::vector<float> result(a.size());
    auto bytes = a.size() * sizeof(float);
    DeviceBuffer left(bytes), right(bytes), output(bytes);
    Check(cudaMemcpy(left.data, a.data(), bytes, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(right.data, b.data(), bytes, cudaMemcpyHostToDevice));
    unsigned tiles = (n - 1) / Tile + 1;
    Multiply<<<dim3(tiles, tiles), dim3(Tile, Tile)>>>(left.data, right.data, output.data, n);
    Check(cudaGetLastError());
    Check(cudaMemcpy(result.data(), output.data, bytes, cudaMemcpyDeviceToHost));
    return result;
}

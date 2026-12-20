#include "block_gemm_cuda.h"
#include <cstddef>
#include <cuda_runtime.h>
#include <stdexcept>

namespace {

void CheckCUDA(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float *data = nullptr;
    std::size_t capacity = 0;

    ~DeviceBuffer() { cudaFree(data); }

    void Reserve(std::size_t count) {
        if (count <= capacity)
            return;
        float *next = nullptr;
        CheckCUDA(cudaMalloc(reinterpret_cast<void **>(&next), count * sizeof(float)));
        cudaFree(data);
        data = next;
        capacity = count;
    }
};

constexpr int kTile = 16;

__global__ void BlockGemmKernel(const float *__restrict__ a, const float *__restrict__ b,
                                float *__restrict__ c, int n) {
    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * kTile + ty;
    const int col = blockIdx.x * kTile + tx;
    float sum = 0.0f;
    for (int start = 0; start < n; start += kTile) {
        tile_a[ty][tx] =
            row < n && start + tx < n ? a[static_cast<std::size_t>(row) * n + start + tx] : 0.0f;
        tile_b[ty][tx] =
            start + ty < n && col < n ? b[static_cast<std::size_t>(start + ty) * n + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k) {
            sum = fmaf(tile_a[ty][k], tile_b[k][tx], sum);
        }
        // Every thread must finish reading before the next tile is loaded.
        __syncthreads();
    }
    if (row < n && col < n)
        c[static_cast<std::size_t>(row) * n + col] = sum;
}

} // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float> &a, const std::vector<float> &b, int n) {

    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("Expected two n*n matrices and n >= 0");
    }
    if (n == 0)
        return {};
    static thread_local DeviceBuffer device_a, device_b, device_c;
    device_a.Reserve(a.size());
    device_b.Reserve(b.size());
    device_c.Reserve(a.size());
    const std::size_t bytes = a.size() * sizeof(float);
    CheckCUDA(cudaMemcpy(device_a.data, a.data(), bytes, cudaMemcpyHostToDevice));
    CheckCUDA(cudaMemcpy(device_b.data, b.data(), bytes, cudaMemcpyHostToDevice));
    const dim3 block(kTile, kTile);
    const dim3 grid((n + kTile - 1) / kTile, (n + kTile - 1) / kTile);
    BlockGemmKernel<<<grid, block>>>(device_a.data, device_b.data, device_c.data, n);
    CheckCUDA(cudaGetLastError());
    std::vector<float> result(a.size());
    CheckCUDA(cudaMemcpy(result.data(), device_c.data, bytes, cudaMemcpyDeviceToHost));
    return result;
}

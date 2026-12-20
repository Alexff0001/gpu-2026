#include "block_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <stdexcept>

namespace {

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

constexpr int tile = 16;

__global__ void multiplyTiles(const float* a, const float* b, float* c, int n) {
    __shared__ float tileA[tile][tile];
    __shared__ float tileB[tile][tile];
    __shared__ float tileC[tile][tile];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int row = blockIdx.y * tile + y;
    const int col = blockIdx.x * tile + x;
    tileC[y][x] = 0.0f;

    for (int start = 0; start < n; start += tile) {
        tileA[y][x] = row < n && start + x < n
            ? a[static_cast<std::size_t>(row) * n + start + x] : 0.0f;
        tileB[y][x] = start + y < n && col < n
            ? b[static_cast<std::size_t>(start + y) * n + col] : 0.0f;
        __syncthreads();

        float sum = tileC[y][x];
        #pragma unroll
        for (int k = 0; k < tile; ++k) {
            sum = fmaf(tileA[y][k], tileB[k][x], sum);
        }
        tileC[y][x] = sum;
        __syncthreads();
    }
    if (row < n && col < n) c[static_cast<std::size_t>(row) * n + col] = tileC[y][x];
}

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (n < 0 || a.size() != count || b.size() != count) {
        throw std::invalid_argument("Expected two n by n matrices");
    }
    if (n == 0) return {};

    const std::size_t bytes = count * sizeof(float);
    float* data = nullptr;
    checkCuda(cudaMalloc(&data, 3 * bytes));
    const std::unique_ptr<float, decltype(&cudaFree)> allocation(data, cudaFree);
    float* deviceB = data + count;
    float* deviceC = deviceB + count;
    checkCuda(cudaMemcpy(data, a.data(), bytes, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(deviceB, b.data(), bytes, cudaMemcpyHostToDevice));

    const dim3 threads(tile, tile);
    const dim3 blocks((n + tile - 1) / tile, (n + tile - 1) / tile);
    multiplyTiles<<<blocks, threads>>>(data, deviceB, deviceC, n);
    checkCuda(cudaGetLastError());

    std::vector<float> result(count);
    checkCuda(cudaMemcpy(result.data(), deviceC, bytes, cudaMemcpyDeviceToHost));
    return result;
}

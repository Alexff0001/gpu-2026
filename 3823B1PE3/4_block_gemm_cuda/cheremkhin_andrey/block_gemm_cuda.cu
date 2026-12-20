#include "block_gemm_cuda.h"

#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>

namespace {

constexpr int tile = 16;

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

__global__ void blockGemmKernel(const float* a, const float* b, float* c, size_t n) {
    __shared__ float tileA[tile][tile];
    __shared__ float tileB[tile][tile];
    __shared__ float tileC[tile][tile];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const size_t row = blockIdx.y * tile + y;
    const size_t col = blockIdx.x * tile + x;
    tileC[y][x] = 0.0f;

    for (size_t base = 0; base < n; base += tile) {
        // All threads must reach both barriers, including those outside the matrix.
        tileA[y][x] = row < n && base + x < n ? a[row * n + base + x] : 0.0f;
        tileB[y][x] = base + y < n && col < n ? b[(base + y) * n + col] : 0.0f;
        __syncthreads();

        float sum = tileC[y][x];
        #pragma unroll
        for (int k = 0; k < tile; ++k) {
            sum += tileA[y][k] * tileB[k][x];
        }
        tileC[y][x] = sum;
        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = tileC[y][x];
    }
}

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    const size_t count = static_cast<size_t>(n) * n;
    if (n < 0 || a.size() != count || b.size() != count) {
        throw std::invalid_argument("Expected two n x n matrices");
    }
    if (n == 0) return {};

    const size_t bytes = count * sizeof(float);
    float* buffer = nullptr;
    checkCuda(cudaMalloc(&buffer, 3 * bytes));
    std::unique_ptr<float, decltype(&cudaFree)> storage(buffer, cudaFree);
    float* dA = storage.get();
    float* dB = dA + count;
    float* dC = dB + count;
    checkCuda(cudaMemcpy(dA, a.data(), bytes, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(dB, b.data(), bytes, cudaMemcpyHostToDevice));

    const unsigned blocks = (n - 1) / tile + 1;
    blockGemmKernel<<<dim3(blocks, blocks), dim3(tile, tile)>>>(dA, dB, dC, n);
    checkCuda(cudaGetLastError());

    std::vector<float> result(count);
    checkCuda(cudaMemcpy(result.data(), dC, bytes, cudaMemcpyDeviceToHost));
    return result;
}

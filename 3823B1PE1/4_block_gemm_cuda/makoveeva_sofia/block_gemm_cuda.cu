#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

namespace {

constexpr int kTile = 16;
constexpr int kThreads = kTile * kTile;  // 256 потоков на блок

__global__ void BlockGemmTiled(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c,
                               int n) {
    __shared__ float tile_a[kTile][kTile + 1];
    __shared__ float tile_b[kTile][kTile + 1];

    const int tid = threadIdx.x;
    const int local_row = tid / kTile;
    const int local_col = tid % kTile;

    const int row = blockIdx.y * kTile + local_row;
    const int col = blockIdx.x * kTile + local_col;

    float sum = 0.0f;

    for (int k0 = 0; k0 < n; k0 += kTile) {
        tile_a[local_row][local_col] = a[static_cast<size_t>(row) * n + k0 + local_col];
        tile_b[local_row][local_col] = b[static_cast<size_t>(k0 + local_row) * n + col];
        __syncthreads();

#pragma unroll
        for (int k = 0; k < kTile; ++k) {
            sum += tile_a[local_row][k] * tile_b[k][local_col];
        }
        __syncthreads();
    }

    c[static_cast<size_t>(row) * n + col] = sum;
}

__global__ void GemmNaiveGuarded(const float* __restrict__ a,
                                 const float* __restrict__ b,
                                 float* __restrict__ c,
                                 int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) {
        return;
    }
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += a[static_cast<size_t>(row) * n + k] * b[static_cast<size_t>(k) * n + col];
    }
    c[static_cast<size_t>(row) * n + col] = sum;
}

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    const size_t elements = static_cast<size_t>(n) * n;
    const size_t bytes = elements * sizeof(float);

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice);

    if (n >= kTile) {
        dim3 grid(n / kTile, n / kTile);
        BlockGemmTiled<<<grid, kThreads>>>(d_a, d_b, d_c, n);
    } else if (n > 0) {
        dim3 block(16, 16);
        dim3 grid((n + 15) / 16, (n + 15) / 16);
        GemmNaiveGuarded<<<grid, block>>>(d_a, d_b, d_c, n);
    }

    std::vector<float> c(elements);
    if (elements > 0) {
        cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost);
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return c;
}
#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kTile = 32;

void Check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

__global__ void BlockGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c,
                                int n) {
    __shared__ float tile_a[kTile][kTile + 1];
    __shared__ float tile_b[kTile][kTile + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * kTile + ty;
    const int col = blockIdx.x * kTile + tx;

    float sum = 0.0f;

    for (int k0 = 0; k0 < n; k0 += kTile) {
        const int a_col = k0 + tx;
        const int b_row = k0 + ty;
        tile_a[ty][tx] = (row < n && a_col < n)
                             ? a[static_cast<std::size_t>(row) * n + a_col]
                             : 0.0f;
        tile_b[ty][tx] = (b_row < n && col < n)
                             ? b[static_cast<std::size_t>(b_row) * n + col]
                             : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < kTile; ++k) {
            sum += tile_a[ty][k] * tile_b[k][tx];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        c[static_cast<std::size_t>(row) * n + col] = sum;
    }
}

struct DeviceBuffers {
    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;
    std::size_t capacity = 0;

    void Reserve(std::size_t count) {
        if (count <= capacity) {
            return;
        }
        if (a != nullptr) {
            Check(cudaFree(a));
            Check(cudaFree(b));
            Check(cudaFree(c));
        }
        Check(cudaMalloc(reinterpret_cast<void**>(&a), count * sizeof(float)));
        Check(cudaMalloc(reinterpret_cast<void**>(&b), count * sizeof(float)));
        Check(cudaMalloc(reinterpret_cast<void**>(&c), count * sizeof(float)));
        capacity = count;
    }
};

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }
    const std::size_t count = static_cast<std::size_t>(n) * n;
    const std::size_t bytes = count * sizeof(float);

    static DeviceBuffers buffers;
    buffers.Reserve(count);
    float* d_a = buffers.a;
    float* d_b = buffers.b;
    float* d_c = buffers.c;

    Check(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    const dim3 block(kTile, kTile);
    const dim3 grid((n + kTile - 1) / kTile, (n + kTile - 1) / kTile);
    BlockGemmKernel<<<grid, block>>>(d_a, d_b, d_c, n);
    Check(cudaGetLastError());

    std::vector<float> c(count);
    Check(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    return c;
}

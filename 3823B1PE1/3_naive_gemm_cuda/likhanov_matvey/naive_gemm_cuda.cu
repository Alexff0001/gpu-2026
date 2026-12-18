#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kBlock = 16;
constexpr int kPerThread = 4;
constexpr int kTile = kBlock * kPerThread;

void Check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

__global__ void NaiveGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c,
                                int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) {
        return;
    }
    float sum = 0.0f;
    const float* a_row = a + static_cast<std::size_t>(row) * n;
    for (int k = 0; k < n; ++k) {
        sum += a_row[k] * b[static_cast<std::size_t>(k) * n + col];
    }
    c[static_cast<std::size_t>(row) * n + col] = sum;
}

__global__ void TiledGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c,
                                int n) {
    const int row0 = (blockIdx.y * kBlock + threadIdx.y) * kPerThread;
    const int col0 = (blockIdx.x * kBlock + threadIdx.x) * kPerThread;

    float acc[kPerThread][kPerThread];
#pragma unroll
    for (int r = 0; r < kPerThread; ++r) {
#pragma unroll
        for (int s = 0; s < kPerThread; ++s) {
            acc[r][s] = 0.0f;
        }
    }

    for (int k = 0; k < n; ++k) {
        float a_vals[kPerThread];
        float b_vals[kPerThread];
#pragma unroll
        for (int r = 0; r < kPerThread; ++r) {
            const int row = row0 + r;
            a_vals[r] = (row < n) ? a[static_cast<std::size_t>(row) * n + k] : 0.0f;
        }
#pragma unroll
        for (int s = 0; s < kPerThread; ++s) {
            const int col = col0 + s;
            b_vals[s] = (col < n) ? b[static_cast<std::size_t>(k) * n + col] : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < kPerThread; ++r) {
#pragma unroll
            for (int s = 0; s < kPerThread; ++s) {
                acc[r][s] += a_vals[r] * b_vals[s];
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kPerThread; ++r) {
        const int row = row0 + r;
        if (row >= n) {
            continue;
        }
#pragma unroll
        for (int s = 0; s < kPerThread; ++s) {
            const int col = col0 + s;
            if (col < n) {
                c[static_cast<std::size_t>(row) * n + col] = acc[r][s];
            }
        }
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

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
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

    if (n >= kTile) {
        const dim3 block(kBlock, kBlock);
        const dim3 grid((n + kTile - 1) / kTile, (n + kTile - 1) / kTile);
        TiledGemmKernel<<<grid, block>>>(d_a, d_b, d_c, n);
    } else {
        const dim3 block(kBlock, kBlock);
        const dim3 grid((n + kBlock - 1) / kBlock, (n + kBlock - 1) / kBlock);
        NaiveGemmKernel<<<grid, block>>>(d_a, d_b, d_c, n);
    }
    Check(cudaGetLastError());

    std::vector<float> c(count);
    Check(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    return c;
}

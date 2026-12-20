#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error '%s' at %s:%d\n",                \
                         cudaGetErrorString(err_), __FILE__, __LINE__);       \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

#define TILE 32

__global__ void BlockGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c, int n) {
    __shared__ float a_tile[TILE][TILE];
    __shared__ float b_tile[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    const int tiles = (n + TILE - 1) / TILE;

    for (int t = 0; t < tiles; ++t) {
        const int a_col = t * TILE + tx;
        const int b_row = t * TILE + ty;

        a_tile[ty][tx] = (row < n && a_col < n)
                             ? a[static_cast<size_t>(row) * n + a_col] : 0.0f;
        b_tile[ty][tx] = (b_row < n && col < n)
                             ? b[static_cast<size_t>(b_row) * n + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc = fmaf(a_tile[ty][k], b_tile[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        c[static_cast<size_t>(row) * n + col] = acc;
    }
}

namespace {

struct DeviceCache {
    float* ptr = nullptr;
    size_t capacity = 0;
};

DeviceCache& Cache() {
    static DeviceCache cache;
    return cache;
}

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) return std::vector<float>();
    const size_t count = static_cast<size_t>(n) * n;
    const size_t bytes = count * sizeof(float);

    DeviceCache& cache = Cache();
    if (cache.capacity < 3 * count) {
        if (cache.ptr) CUDA_CHECK(cudaFree(cache.ptr));
        CUDA_CHECK(cudaMalloc(&cache.ptr, 3 * bytes));
        cache.capacity = 3 * count;
    }
    float* d_a = cache.ptr;
    float* d_b = d_a + count;
    float* d_c = d_b + count;

    CUDA_CHECK(cudaMemcpyAsync(d_a, a.data(), bytes, cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaMemcpyAsync(d_b, b.data(), bytes, cudaMemcpyHostToDevice, 0));

    const dim3 block(TILE, TILE);
    const dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    BlockGemmKernel<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());

    std::vector<float> c(count);

    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    return c;
}

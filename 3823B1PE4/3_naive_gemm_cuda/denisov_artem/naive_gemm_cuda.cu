#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

namespace {

// One thread computes one element of C.
// threadIdx.x runs along the columns, so within a warp:
//   - a[row * n + k] is the same address for all threads (broadcast);
//   - b[k * n + col] are consecutive addresses (coalesced);
//   - c[row * n + col] writes are coalesced.
__global__ void NaiveGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;

    const float* a_row = a + (size_t)row * n;
    const float* b_col = b + col;
    float sum = 0.0f;
#pragma unroll 8
    for (int k = 0; k < n; ++k) {
        sum = fmaf(__ldg(a_row + k), __ldg(b_col + (size_t)k * n), sum);
    }
    c[(size_t)row * n + col] = sum;
}

struct DeviceBuffers {
    float *a = nullptr, *b = nullptr, *c = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;

    void Reserve(size_t count) {
        if (!stream) cudaStreamCreate(&stream);
        if (count <= capacity) return;
        if (a) cudaFree(a);
        if (b) cudaFree(b);
        if (c) cudaFree(c);
        cudaMalloc(&a, count * sizeof(float));
        cudaMalloc(&b, count * sizeof(float));
        cudaMalloc(&c, count * sizeof(float));
        capacity = count;
    }
};

DeviceBuffers g_buf;

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) return {};
    const size_t count = (size_t)n * n;
    const size_t bytes = count * sizeof(float);
    g_buf.Reserve(count);

    cudaMemcpyAsync(g_buf.a, a.data(), bytes, cudaMemcpyHostToDevice,
                    g_buf.stream);
    cudaMemcpyAsync(g_buf.b, b.data(), bytes, cudaMemcpyHostToDevice,
                    g_buf.stream);

    const int bx = n < 32 ? n : 32;
    const int by = n < 8 ? n : 8;
    dim3 block(bx, by);
    dim3 grid((n + bx - 1) / bx, (n + by - 1) / by);
    NaiveGemmKernel<<<grid, block, 0, g_buf.stream>>>(g_buf.a, g_buf.b,
                                                      g_buf.c, n);

    // Host allocation overlaps with the kernel.
    std::vector<float> c(count);

    cudaMemcpyAsync(c.data(), g_buf.c, bytes, cudaMemcpyDeviceToHost,
                    g_buf.stream);
    cudaStreamSynchronize(g_buf.stream);
    return c;
}

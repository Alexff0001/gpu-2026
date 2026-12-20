#include "naive_gemm_cuda.h"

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

__global__ void NaiveGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= n) return;

    const float* a_row = a + static_cast<size_t>(i) * n;
    const float* b_col = b + j;
    float acc = 0.0f;

#pragma unroll 8
    for (int k = 0; k < n; ++k) {
        acc = fmaf(a_row[k], b_col[static_cast<size_t>(k) * n], acc);
    }
    c[static_cast<size_t>(i) * n + j] = acc;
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

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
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

    const dim3 block(32, 8);
    const dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);
    NaiveGemmKernel<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());

    std::vector<float> c(count);

    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    return c;
}

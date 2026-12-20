#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <thread>

namespace {

constexpr int kBlockX = 32;
constexpr int kBlockY = 8;
constexpr int kRows = 4;
constexpr int kCols = 4;

__device__ __forceinline__ float4 Load4(const float* m, int row, int col, int n) {
    return *reinterpret_cast<const float4*>(m + static_cast<std::size_t>(row) * n + col);
}

__global__ void NaiveGemmKernel(const float* __restrict__ a, const float* __restrict__ b,
                                float* __restrict__ c, int n) {
    const int col = 4 * (blockIdx.x * kBlockX + threadIdx.x);
    const int row = kRows * (blockIdx.y * kBlockY + threadIdx.y);

    float4 acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int k = 0; k < n; k += 4) {
        float4 b_rows[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            b_rows[i] = Load4(b, k + i, col, n);
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float4 a4 = Load4(a, row + r, k, n);
            acc[r].x = fmaf(a4.x, b_rows[0].x, acc[r].x);
            acc[r].y = fmaf(a4.x, b_rows[0].y, acc[r].y);
            acc[r].z = fmaf(a4.x, b_rows[0].z, acc[r].z);
            acc[r].w = fmaf(a4.x, b_rows[0].w, acc[r].w);

            acc[r].x = fmaf(a4.y, b_rows[1].x, acc[r].x);
            acc[r].y = fmaf(a4.y, b_rows[1].y, acc[r].y);
            acc[r].z = fmaf(a4.y, b_rows[1].z, acc[r].z);
            acc[r].w = fmaf(a4.y, b_rows[1].w, acc[r].w);

            acc[r].x = fmaf(a4.z, b_rows[2].x, acc[r].x);
            acc[r].y = fmaf(a4.z, b_rows[2].y, acc[r].y);
            acc[r].z = fmaf(a4.z, b_rows[2].z, acc[r].z);
            acc[r].w = fmaf(a4.z, b_rows[2].w, acc[r].w);

            acc[r].x = fmaf(a4.w, b_rows[3].x, acc[r].x);
            acc[r].y = fmaf(a4.w, b_rows[3].y, acc[r].y);
            acc[r].z = fmaf(a4.w, b_rows[3].z, acc[r].z);
            acc[r].w = fmaf(a4.w, b_rows[3].w, acc[r].w);
        }
    }

#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        *reinterpret_cast<float4*>(c + static_cast<std::size_t>(row + r) * n + col) = acc[r];
    }
}

__global__ void NaiveGemmSmallKernel(const float* __restrict__ a, const float* __restrict__ b,
                                     float* __restrict__ c, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) {
        return;
    }
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[row * n + k], b[k * n + col], sum);
    }
    c[row * n + col] = sum;
}

struct DeviceCache {
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    cudaStream_t stream = nullptr;
    std::size_t capacity = 0;
};

DeviceCache& Cache() {
    static DeviceCache cache;
    return cache;
}

void Ensure(std::size_t elements) {
    DeviceCache& cache = Cache();
    if (cache.stream == nullptr) {
        cudaStreamCreateWithFlags(&cache.stream, cudaStreamNonBlocking);
    }
    if (elements <= cache.capacity) {
        return;
    }
    if (cache.d_a != nullptr) {
        cudaFree(cache.d_a);
        cudaFree(cache.d_b);
        cudaFree(cache.d_c);
    }
    const std::size_t bytes = elements * sizeof(float);
    cudaMalloc(&cache.d_a, bytes);
    cudaMalloc(&cache.d_b, bytes);
    cudaMalloc(&cache.d_c, bytes);
    cache.capacity = elements;
}

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n <= 0) {
        return {};
    }

    const std::size_t elements = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    Ensure(elements);
    DeviceCache& cache = Cache();
    const std::size_t bytes = elements * sizeof(float);

    std::vector<float> output;
    std::thread preparer([&]() { output.resize(elements); });

    cudaMemcpyAsync(cache.d_a, a.data(), bytes, cudaMemcpyHostToDevice, cache.stream);
    cudaMemcpyAsync(cache.d_b, b.data(), bytes, cudaMemcpyHostToDevice, cache.stream);

    constexpr int kTileCols = kBlockX * kCols;
    constexpr int kTileRows = kBlockY * kRows;
    if (n >= kTileCols && (n % kTileCols) == 0 && (n % kTileRows) == 0) {
        dim3 block(kBlockX, kBlockY);
        dim3 grid(n / kTileCols, n / kTileRows);
        NaiveGemmKernel<<<grid, block, 0, cache.stream>>>(cache.d_a, cache.d_b, cache.d_c, n);
    } else {
        dim3 block(16, 16);
        dim3 grid((n + 15) / 16, (n + 15) / 16);
        NaiveGemmSmallKernel<<<grid, block, 0, cache.stream>>>(cache.d_a, cache.d_b, cache.d_c, n);
    }

    preparer.join();
    cudaMemcpyAsync(output.data(), cache.d_c, bytes, cudaMemcpyDeviceToHost, cache.stream);
    cudaStreamSynchronize(cache.stream);
    return output;
}

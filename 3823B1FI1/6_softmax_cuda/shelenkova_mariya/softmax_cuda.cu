#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            throw std::runtime_error(std::string("CUDA error: ") +              \
                                     cudaGetErrorString(err_));                 \
        }                                                                       \
    } while (0)

namespace {

constexpr int kMaxCachedRow = 8192;

__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float BlockMax(float v, float* red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    v = WarpMax(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = (lane < warps) ? red[lane] : -INFINITY;
    return WarpMax(v);
}

__device__ __forceinline__ float BlockSum(float v, float* red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    v = WarpSum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = (lane < warps) ? red[lane] : 0.0f;
    return WarpSum(v);
}

template <bool kVec, bool kCache>
__global__ void SoftmaxKernel(float* __restrict__ data, int row_size) {
    extern __shared__ float cache[];
    __shared__ float red_max[32];
    __shared__ float red_sum[32];

    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    float* row = data + static_cast<size_t>(blockIdx.x) * row_size;

    float m = -INFINITY;
    float s = 0.0f;

    if (kVec) {
        float4* row4 = reinterpret_cast<float4*>(row);
        float4* cache4 = reinterpret_cast<float4*>(cache);
        const int n4 = row_size >> 2;

        for (int i = tid; i < n4; i += threads) {
            const float4 v = row4[i];
            if (kCache) cache4[i] = v;
            m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
        m = BlockMax(m, red_max);

        for (int i = tid; i < n4; i += threads) {
            float4 v = kCache ? cache4[i] : row4[i];
            v.x = __expf(v.x - m);
            v.y = __expf(v.y - m);
            v.z = __expf(v.z - m);
            v.w = __expf(v.w - m);
            if (kCache) cache4[i] = v;
            s += (v.x + v.y) + (v.z + v.w);
        }
        s = BlockSum(s, red_sum);

        const float inv = 1.0f / s;
        for (int i = tid; i < n4; i += threads) {
            float4 v = kCache ? cache4[i] : row4[i];
            if (!kCache) {
                v.x = __expf(v.x - m);
                v.y = __expf(v.y - m);
                v.z = __expf(v.z - m);
                v.w = __expf(v.w - m);
            }
            v.x *= inv;
            v.y *= inv;
            v.z *= inv;
            v.w *= inv;
            row4[i] = v;
        }
    } else {
        for (int i = tid; i < row_size; i += threads) {
            m = fmaxf(m, row[i]);
        }
        m = BlockMax(m, red_max);

        for (int i = tid; i < row_size; i += threads) {
            s += __expf(row[i] - m);
        }
        s = BlockSum(s, red_sum);

        const float inv = 1.0f / s;
        for (int i = tid; i < row_size; i += threads) {
            row[i] = __expf(row[i] - m) * inv;
        }
    }
}

constexpr int kStreams = 4;

struct GpuContext {
    float* d_buf = nullptr;
    size_t capacity = 0;
    cudaStream_t streams[kStreams];
    bool inited = false;

    void EnsureInit() {
        if (inited) return;
        for (int i = 0; i < kStreams; ++i) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        }
        inited = true;
    }

    void EnsureCapacity(size_t elems) {
        if (elems <= capacity) return;
        if (d_buf) {
            CUDA_CHECK(cudaFree(d_buf));
            d_buf = nullptr;
            capacity = 0;
        }
        CUDA_CHECK(cudaMalloc(&d_buf, elems * sizeof(float)));
        capacity = elems;
    }

    ~GpuContext() {
        if (d_buf) cudaFree(d_buf);
        if (inited) {
            for (int i = 0; i < kStreams; ++i) cudaStreamDestroy(streams[i]);
        }
    }
};

GpuContext& Context() {
    static GpuContext ctx;
    return ctx;
}

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0 || input.empty()) {
        return std::vector<float>();
    }
    const size_t total = input.size();
    if (total % static_cast<size_t>(row_count) != 0) {
        throw std::invalid_argument("SoftmaxCUDA: input.size() must be divisible by row_count");
    }
    const int row_size = static_cast<int>(total / static_cast<size_t>(row_count));

    GpuContext& ctx = Context();
    ctx.EnsureInit();
    ctx.EnsureCapacity(total);

    const bool vec = (row_size % 4) == 0;
    const bool cached = vec && row_size <= kMaxCachedRow;
    int threads = 32;
    if (vec) {
        const int n4 = row_size / 4;
        threads = std::min(1024, std::max(32, n4));
        threads = (threads + 31) / 32 * 32;
    }
    const size_t smem = cached ? static_cast<size_t>(row_size) * sizeof(float) : 0;

    const int num_chunks = (total >= (1u << 20) && row_count >= kStreams) ? kStreams : 1;
    const int rows_per_chunk = (row_count + num_chunks - 1) / num_chunks;

    int chunk_rows[kStreams];
    size_t chunk_off[kStreams];

    for (int ch = 0; ch < num_chunks; ++ch) {
        const int first_row = ch * rows_per_chunk;
        const int rows = std::max(0, std::min(rows_per_chunk, row_count - first_row));
        chunk_rows[ch] = rows;
        chunk_off[ch] = static_cast<size_t>(first_row) * row_size;
        if (rows == 0) continue;

        cudaStream_t s = ctx.streams[ch];
        const size_t bytes = static_cast<size_t>(rows) * row_size * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(ctx.d_buf + chunk_off[ch], input.data() + chunk_off[ch], bytes,
                                   cudaMemcpyHostToDevice, s));
        float* d_chunk = ctx.d_buf + chunk_off[ch];
        if (!vec) {
            SoftmaxKernel<false, false><<<rows, threads, 0, s>>>(d_chunk, row_size);
        } else if (cached) {
            SoftmaxKernel<true, true><<<rows, threads, smem, s>>>(d_chunk, row_size);
        } else {
            SoftmaxKernel<true, false><<<rows, threads, 0, s>>>(d_chunk, row_size);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    std::vector<float> result(total);

    for (int ch = 0; ch < num_chunks; ++ch) {
        if (chunk_rows[ch] == 0) continue;
        const size_t bytes = static_cast<size_t>(chunk_rows[ch]) * row_size * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(result.data() + chunk_off[ch], ctx.d_buf + chunk_off[ch], bytes,
                                   cudaMemcpyDeviceToHost, ctx.streams[ch]));
    }
    for (int ch = 0; ch < num_chunks; ++ch) {
        if (chunk_rows[ch] == 0) continue;
        CUDA_CHECK(cudaStreamSynchronize(ctx.streams[ch]));
    }

    return result;
}

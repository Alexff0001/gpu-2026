#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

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

constexpr int kTile = 32;

template <bool kGuard>
__global__ void BlockGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c,
                                int n, int rows) {
    __shared__ float as[kTile][kTile];
    __shared__ float bs[kTile][kTile];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * kTile + ty;
    const int col = blockIdx.x * kTile + tx;

    float acc = 0.0f;

    for (int t = 0; t < n; t += kTile) {
        const int ak = t + tx;
        const int bk = t + ty;
        if (kGuard) {
            as[ty][tx] = (row < rows && ak < n) ? a[static_cast<size_t>(row) * n + ak] : 0.0f;
            bs[ty][tx] = (bk < n && col < n) ? b[static_cast<size_t>(bk) * n + col] : 0.0f;
        } else {
            as[ty][tx] = a[static_cast<size_t>(row) * n + ak];
            bs[ty][tx] = b[static_cast<size_t>(bk) * n + col];
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc = fmaf(as[ty][k], bs[k][tx], acc);
        }
        __syncthreads();
    }

    if (kGuard) {
        if (row < rows && col < n) {
            c[static_cast<size_t>(row) * n + col] = acc;
        }
    } else {
        c[static_cast<size_t>(row) * n + col] = acc;
    }
}

constexpr int kStreams = 4;

struct GpuContext {
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    size_t capacity = 0;
    cudaStream_t streams[kStreams];
    cudaEvent_t b_ready;
    bool inited = false;

    void EnsureInit() {
        if (inited) return;
        for (int i = 0; i < kStreams; ++i) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&b_ready, cudaEventDisableTiming));
        inited = true;
    }

    void Release() {
        if (d_a) cudaFree(d_a);
        if (d_b) cudaFree(d_b);
        if (d_c) cudaFree(d_c);
        d_a = d_b = d_c = nullptr;
        capacity = 0;
    }

    void EnsureCapacity(size_t elems) {
        if (elems <= capacity) return;
        Release();
        const size_t bytes = elems * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_a, bytes));
        CUDA_CHECK(cudaMalloc(&d_b, bytes));
        CUDA_CHECK(cudaMalloc(&d_c, bytes));
        capacity = elems;
    }

    ~GpuContext() {
        Release();
        if (inited) {
            for (int i = 0; i < kStreams; ++i) cudaStreamDestroy(streams[i]);
            cudaEventDestroy(b_ready);
        }
    }
};

GpuContext& Context() {
    static GpuContext ctx;
    return ctx;
}

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return std::vector<float>();
    }
    const size_t elems = static_cast<size_t>(n) * static_cast<size_t>(n);
    if (a.size() != elems || b.size() != elems) {
        throw std::invalid_argument("BlockGemmCUDA: matrix size must be n*n");
    }

    GpuContext& ctx = Context();
    ctx.EnsureInit();
    ctx.EnsureCapacity(elems);
    const size_t bytes = elems * sizeof(float);

    const bool guard = (n % kTile) != 0;
    const int num_chunks = (!guard && n >= 512) ? kStreams : 1;
    const int rows_per_chunk = n / num_chunks;

    CUDA_CHECK(cudaMemcpyAsync(ctx.d_b, b.data(), bytes, cudaMemcpyHostToDevice, ctx.streams[0]));
    CUDA_CHECK(cudaEventRecord(ctx.b_ready, ctx.streams[0]));

    const dim3 block(kTile, kTile);
    for (int ch = 0; ch < num_chunks; ++ch) {
        cudaStream_t s = ctx.streams[ch];
        const size_t off = static_cast<size_t>(ch) * rows_per_chunk * static_cast<size_t>(n);
        const size_t chunk_bytes = static_cast<size_t>(rows_per_chunk) * n * sizeof(float);

        CUDA_CHECK(cudaMemcpyAsync(ctx.d_a + off, a.data() + off, chunk_bytes,
                                   cudaMemcpyHostToDevice, s));
        if (ch != 0) {
            CUDA_CHECK(cudaStreamWaitEvent(s, ctx.b_ready, 0));
        }

        const dim3 grid((n + kTile - 1) / kTile, (rows_per_chunk + kTile - 1) / kTile);
        if (guard) {
            BlockGemmKernel<true><<<grid, block, 0, s>>>(ctx.d_a + off, ctx.d_b, ctx.d_c + off,
                                                         n, rows_per_chunk);
        } else {
            BlockGemmKernel<false><<<grid, block, 0, s>>>(ctx.d_a + off, ctx.d_b, ctx.d_c + off,
                                                          n, rows_per_chunk);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    std::vector<float> result(elems);

    for (int ch = 0; ch < num_chunks; ++ch) {
        const size_t off = static_cast<size_t>(ch) * rows_per_chunk * static_cast<size_t>(n);
        const size_t chunk_bytes = static_cast<size_t>(rows_per_chunk) * n * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(result.data() + off, ctx.d_c + off, chunk_bytes,
                                   cudaMemcpyDeviceToHost, ctx.streams[ch]));
    }
    for (int ch = 0; ch < num_chunks; ++ch) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.streams[ch]));
    }

    return result;
}

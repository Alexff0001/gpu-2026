#include "gemm_cublas.h"

#include <cublas_v2.h>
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

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t st_ = (call);                                            \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                     \
            throw std::runtime_error(std::string("cuBLAS error: ") +            \
                                     std::to_string(static_cast<int>(st_)));    \
        }                                                                       \
    } while (0)

namespace {

constexpr int kStreams = 4;

struct GpuContext {
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    size_t capacity = 0;
    cudaStream_t streams[kStreams];
    cublasHandle_t handles[kStreams];
    cudaEvent_t b_ready;
    bool inited = false;

    void EnsureInit() {
        if (inited) return;
        for (int i = 0; i < kStreams; ++i) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
            CUBLAS_CHECK(cublasCreate(&handles[i]));
            CUBLAS_CHECK(cublasSetStream(handles[i], streams[i]));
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
            for (int i = 0; i < kStreams; ++i) {
                cublasDestroy(handles[i]);
                cudaStreamDestroy(streams[i]);
            }
            cudaEventDestroy(b_ready);
        }
    }
};

GpuContext& Context() {
    static GpuContext ctx;
    return ctx;
}

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0) {
        return std::vector<float>();
    }
    const size_t elems = static_cast<size_t>(n) * static_cast<size_t>(n);
    if (a.size() != elems || b.size() != elems) {
        throw std::invalid_argument("GemmCUBLAS: matrix size must be n*n");
    }

    GpuContext& ctx = Context();
    ctx.EnsureInit();
    ctx.EnsureCapacity(elems);
    const size_t bytes = elems * sizeof(float);

    const int num_chunks = (n >= 512) ? kStreams : 1;
    const int rows_per_chunk = n / num_chunks;

    CUDA_CHECK(cudaMemcpyAsync(ctx.d_b, b.data(), bytes, cudaMemcpyHostToDevice, ctx.streams[0]));
    CUDA_CHECK(cudaEventRecord(ctx.b_ready, ctx.streams[0]));

    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (int ch = 0; ch < num_chunks; ++ch) {
        cudaStream_t s = ctx.streams[ch];
        const size_t off = static_cast<size_t>(ch) * rows_per_chunk * static_cast<size_t>(n);
        const size_t chunk_bytes = static_cast<size_t>(rows_per_chunk) * n * sizeof(float);

        CUDA_CHECK(cudaMemcpyAsync(ctx.d_a + off, a.data() + off, chunk_bytes,
                                   cudaMemcpyHostToDevice, s));
        if (ch != 0) {
            CUDA_CHECK(cudaStreamWaitEvent(s, ctx.b_ready, 0));
        }

        CUBLAS_CHECK(cublasSgemm(ctx.handles[ch], CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, rows_per_chunk, n,
                                 &alpha,
                                 ctx.d_b, n,
                                 ctx.d_a + off, n,
                                 &beta,
                                 ctx.d_c + off, n));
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

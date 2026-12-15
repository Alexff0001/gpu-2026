#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",               \
                         cudaGetErrorString(err_), __FILE__, __LINE__);    \
            std::abort();                                                  \
        }                                                                  \
    } while (0)

#define CUBLAS_CHECK(call)                                                 \
    do {                                                                   \
        cublasStatus_t status_ = (call);                                   \
        if (status_ != CUBLAS_STATUS_SUCCESS) {                            \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n",             \
                         static_cast<int>(status_), __FILE__, __LINE__);   \
            std::abort();                                                  \
        }                                                                  \
    } while (0)

namespace {

constexpr int kStrips = 8;
constexpr int kMinRows = 128;

struct Context {
    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;
    std::size_t capacity = 0;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t streams[kStrips] = {};
    cublasHandle_t handles[kStrips] = {};
    cudaEvent_t a_ready[kStrips] = {};
    cudaEvent_t b_ready[2] = {};
    bool initialized = false;

    void Init() {
        if (initialized) {
            return;
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        for (int i = 0; i < kStrips; ++i) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&a_ready[i], cudaEventDisableTiming));
            CUBLAS_CHECK(cublasCreate(&handles[i]));
            CUBLAS_CHECK(cublasSetStream(handles[i], streams[i]));
        }
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&b_ready[i], cudaEventDisableTiming));
        }
        initialized = true;
    }

    void Reserve(std::size_t count) {
        if (count <= capacity) {
            return;
        }
        if (capacity > 0) {
            CUDA_CHECK(cudaFree(a));
            CUDA_CHECK(cudaFree(b));
            CUDA_CHECK(cudaFree(c));
        }
        CUDA_CHECK(cudaMalloc(&a, count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&b, count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&c, count * sizeof(float)));
        capacity = count;
    }
};

Context& GetContext() {
    static Context* context = new Context();
    return *context;
}

void Multiply(cublasHandle_t handle, const float* a, const float* b, float* c,
              int n, int rows, int k_begin, int k_end, float beta) {
    const float alpha = 1.0f;
    // Row-major C = A * B is column-major C^T = B^T * A^T. Splitting the
    // reduction dimension k keeps partial results in C (beta = 0 then 1).
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             n, rows, k_end - k_begin, &alpha,
                             b + static_cast<std::size_t>(k_begin) * n, n,
                             a + k_begin, n, &beta, c, n));
}

#if defined(__GLIBC__)
[[maybe_unused]] const bool kHeapTuned = [] {
    mallopt(M_MMAP_MAX, 0);
    mallopt(M_TRIM_THRESHOLD, -1);
    return true;
}();
#endif

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("GemmCUBLAS: invalid matrix dimensions");
    }
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (count == 0) {
        return {};
    }

    Context& ctx = GetContext();
    ctx.Init();
    ctx.Reserve(count);
    const std::size_t bytes = count * sizeof(float);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    const int rows = n / kStrips;
    if (n < kStrips * kMinRows || (n % kStrips) != 0 || (n % 2) != 0) {
        std::vector<float> result(count);
        cudaStream_t stream = ctx.streams[0];
        CUDA_CHECK(cudaMemcpyAsync(ctx.a, a.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ctx.b, b.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUBLAS_CHECK(cublasSgemm(ctx.handles[0], CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, n, n, &alpha, ctx.b, n, ctx.a, n, &beta, ctx.c, n));
        CUDA_CHECK(cudaMemcpyAsync(result.data(), ctx.c, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return result;
    }

    // Output vector initialization overlaps the transfers and cuBLAS calls.
    std::vector<float> result;
    std::thread builder([&] { result.resize(count); });

    const std::size_t strip = static_cast<std::size_t>(rows) * n;
    const std::size_t strip_bytes = strip * sizeof(float);
    const int half = n / 2;
    const std::size_t half_size = static_cast<std::size_t>(half) * n;

    auto copy_b = [&](int part) {
        CUDA_CHECK(cudaMemcpyAsync(ctx.b + part * half_size, b.data() + part * half_size,
                                   half_size * sizeof(float), cudaMemcpyHostToDevice,
                                   ctx.copy_stream));
        CUDA_CHECK(cudaEventRecord(ctx.b_ready[part], ctx.copy_stream));
    };
    auto launch = [&](int part, int strip_index) {
        cudaStream_t stream = ctx.streams[strip_index];
        CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.b_ready[part], 0));
        Multiply(ctx.handles[strip_index],
                 ctx.a + strip_index * strip, ctx.b, ctx.c + strip_index * strip,
                 n, rows, part * half, (part + 1) * half, part == 0 ? 0.0f : 1.0f);
    };

    // Pipeline: copy B half 0, then A strip by strip. When the middle strip is
    // reached, start copying B half 1 while earlier strips already compute.
    const int middle = (kStrips - 1) / 2;
    copy_b(0);
    for (int r = 0; r < kStrips; ++r) {
        CUDA_CHECK(cudaMemcpyAsync(ctx.a + r * strip, a.data() + r * strip, strip_bytes,
                                   cudaMemcpyHostToDevice, ctx.copy_stream));
        CUDA_CHECK(cudaEventRecord(ctx.a_ready[r], ctx.copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(ctx.streams[r], ctx.a_ready[r], 0));
        launch(0, r);
        if (r == middle) {
            copy_b(1);
            for (int q = 0; q <= r; ++q) {
                launch(1, q);
            }
        } else if (r > middle) {
            launch(1, r);
        }
    }

    builder.join();
    for (int r = 0; r < kStrips; ++r) {
        CUDA_CHECK(cudaMemcpyAsync(result.data() + r * strip, ctx.c + r * strip, strip_bytes,
                                   cudaMemcpyDeviceToHost, ctx.streams[r]));
    }
    for (int r = 0; r < kStrips; ++r) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.streams[r]));
    }
    return result;
}

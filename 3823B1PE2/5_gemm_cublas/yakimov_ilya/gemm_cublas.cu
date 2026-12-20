#include "gemm_cublas.h"

#include <cublas_v2.h>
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

#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t st_ = (call);                                          \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                   \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n",                \
                         static_cast<int>(st_), __FILE__, __LINE__);          \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

namespace {

struct Context {
    cublasHandle_t handle = nullptr;
    float* ptr = nullptr;
    size_t capacity = 0;
};

Context& Ctx() {
    static Context ctx;
    return ctx;
}

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0) return std::vector<float>();
    const size_t count = static_cast<size_t>(n) * n;
    const size_t bytes = count * sizeof(float);

    Context& ctx = Ctx();
    if (ctx.handle == nullptr) {
        CUBLAS_CHECK(cublasCreate(&ctx.handle));
    }
    if (ctx.capacity < 3 * count) {
        if (ctx.ptr) CUDA_CHECK(cudaFree(ctx.ptr));
        CUDA_CHECK(cudaMalloc(&ctx.ptr, 3 * bytes));
        ctx.capacity = 3 * count;
    }
    float* d_a = ctx.ptr;
    float* d_b = d_a + count;
    float* d_c = d_b + count;

    CUDA_CHECK(cudaMemcpyAsync(d_a, a.data(), bytes, cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaMemcpyAsync(d_b, b.data(), bytes, cudaMemcpyHostToDevice, 0));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(ctx.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             n, n, n,
                             &alpha,
                             d_b, n,
                             d_a, n,
                             &beta,
                             d_c, n));

    std::vector<float> c(count);

    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    return c;
}

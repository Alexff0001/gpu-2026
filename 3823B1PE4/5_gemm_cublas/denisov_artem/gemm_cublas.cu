#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace {

struct CublasState {
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    float *a = nullptr, *b = nullptr, *c = nullptr;
    size_t capacity = 0;

    void Init(size_t count) {
        if (!handle) {
            cudaStreamCreate(&stream);
            cublasCreate(&handle);
            cublasSetStream(handle, stream);
            cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
        }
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

CublasState g_state;

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0) return {};
    const size_t count = (size_t)n * n;
    const size_t bytes = count * sizeof(float);
    g_state.Init(count);

    cudaMemcpyAsync(g_state.a, a.data(), bytes, cudaMemcpyHostToDevice,
                    g_state.stream);
    cudaMemcpyAsync(g_state.b, b.data(), bytes, cudaMemcpyHostToDevice,
                    g_state.stream);

    // cuBLAS is column-major. A row-major matrix seen as column-major is its
    // transpose, so we compute C^T = B^T * A^T, i.e. pass B first and A
    // second. The column-major result C^T is exactly row-major C.
    // No explicit transposes are needed.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasSgemm(g_state.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
                g_state.b, n, g_state.a, n, &beta, g_state.c, n);

    // Host allocation overlaps with the GEMM.
    std::vector<float> c(count);

    cudaMemcpyAsync(c.data(), g_state.c, bytes, cudaMemcpyDeviceToHost,
                    g_state.stream);
    cudaStreamSynchronize(g_state.stream);
    return c;
}

#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace {

class CublasContext {
public:
    cublasHandle_t handle = nullptr;
    float* ptr = nullptr;
    std::size_t capacity_bytes = 0;

    CublasContext() {
        cublasCreate(&handle);
    }

    ~CublasContext() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
        if (handle != nullptr) {
            cublasDestroy(handle);
        }
    }

    float* GetBuffer(std::size_t required_bytes) {
        if (required_bytes > capacity_bytes) {
            if (ptr != nullptr) {
                cudaFree(ptr);
            }
            cudaMalloc(&ptr, required_bytes);
            capacity_bytes = required_bytes;
        }
        return ptr;
    }
};

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0 || a.empty() || b.empty()) {
        return {};
    }

    const std::size_t elements = static_cast<std::size_t>(n) * n;
    const std::size_t matrix_bytes = elements * sizeof(float);

    static CublasContext ctx;
    float* d_a = ctx.GetBuffer(matrix_bytes * 3);
    float* d_b = d_a + elements;
    float* d_c = d_b + elements;

    cudaMemcpyAsync(d_a, a.data(), matrix_bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_b, b.data(), matrix_bytes, cudaMemcpyHostToDevice, 0);

    constexpr float kAlpha = 1.0f;
    constexpr float kBeta = 0.0f;

    cublasSgemm(ctx.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n,
                n,
                n,
                &kAlpha,
                d_b,
                n,
                d_a,
                n,
                &kBeta,
                d_c,
                n);

    std::vector<float> c(elements);

    cudaMemcpy(c.data(), d_c, matrix_bytes, cudaMemcpyDeviceToHost);

    return c;
}

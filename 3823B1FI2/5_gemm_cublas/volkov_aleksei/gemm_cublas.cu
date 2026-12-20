#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <thread>

namespace {

struct CublasContext {
    cublasHandle_t handle = nullptr;
    bool initialized = false;
    float* ptr = nullptr;
    size_t capacity = 0;

    cublasHandle_t GetHandle() {
        if (!initialized) {
            cublasCreate(&handle);
            initialized = true;
        }
        return handle;
    }

    float* GetBuffer(size_t count) {
        if (count > capacity) {
            if (ptr != nullptr) {
                cudaFree(ptr);
            }
            cudaMalloc(&ptr, count * sizeof(float));
            capacity = count;
        }
        return ptr;
    }

    ~CublasContext() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
        if (initialized) {
            cublasDestroy(handle);
        }
    }
};

CublasContext g_cublas_ctx;

}

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0) {
        return {};
    }

    size_t num_elements = static_cast<size_t>(n) * n;
    size_t bytes = num_elements * sizeof(float);

    cublasHandle_t handle = g_cublas_ctx.GetHandle();
    float* d_mem = g_cublas_ctx.GetBuffer(3 * num_elements);
    float* d_a = d_mem;
    float* d_b = d_mem + num_elements;
    float* d_c = d_mem + 2 * num_elements;

    std::vector<float> c;
    std::thread alloc_thread([&c, num_elements] { c.resize(num_elements); });

    cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasSgemm(handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n,
                n,
                n,
                &alpha,
                d_b,
                n,
                d_a,
                n,
                &beta,
                d_c,
                n);

    alloc_thread.join();

    cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost);

    return c;
}

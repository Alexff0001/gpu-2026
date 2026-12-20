#include "gemm_cublas.h"

#include <cstddef>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <thread>

namespace {

struct CublasGemmState {
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    size_t capacity = 0;

    void Ensure(size_t total) {
        if (handle == nullptr) {
            cudaStreamCreate(&stream);
            cublasCreate(&handle);
            cublasSetStream(handle, stream);
        }
        if (total > capacity) {
            if (d_a != nullptr) cudaFree(d_a);
            if (d_b != nullptr) cudaFree(d_b);
            if (d_c != nullptr) cudaFree(d_c);
            const size_t bytes = total * sizeof(float);
            cudaMalloc(&d_a, bytes);
            cudaMalloc(&d_b, bytes);
            cudaMalloc(&d_c, bytes);
            capacity = total;
        }
    }
};

}

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0) {
        return {};
    }

    static CublasGemmState state;
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t bytes = total * sizeof(float);
    state.Ensure(total);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    std::vector<float> result;
    if (n >= 512) {
        std::thread alloc_thread([&]() { result.resize(total); });
        cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cublasSgemm(state.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    n, n, n, &alpha, state.d_b, n, state.d_a, n, &beta, state.d_c, n);
        alloc_thread.join();
    } else {
        cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cublasSgemm(state.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    n, n, n, &alpha, state.d_b, n, state.d_a, n, &beta, state.d_c, n);
        result.resize(total);
    }

    cudaMemcpyAsync(result.data(), state.d_c, bytes, cudaMemcpyDeviceToHost, state.stream);
    cudaStreamSynchronize(state.stream);

    return result;
}

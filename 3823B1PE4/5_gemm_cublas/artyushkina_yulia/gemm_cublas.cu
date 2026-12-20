#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline void ok_cuda(cudaError_t status, const char* where) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
    }
}

inline void ok_blas(cublasStatus_t status, const char* where) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(where) + ": " + cublasGetStatusString(status));
    }
}

class BlasWorkspace {
public:
    BlasWorkspace() {
        ok_blas(cublasCreate(&handle_), "cublasCreate");
    }

    ~BlasWorkspace() {
        if (handle_ != nullptr) {
            cublasDestroy(handle_);
        }
        if (buf_ != nullptr) {
            cudaFree(buf_);
        }
    }

    BlasWorkspace(const BlasWorkspace&) = delete;
    BlasWorkspace& operator=(const BlasWorkspace&) = delete;

    void ensure(std::size_t elems) {
        if (elems <= elems_) {
            return;
        }
        float* fresh = nullptr;
        ok_cuda(cudaMalloc(reinterpret_cast<void**>(&fresh), 3 * elems * sizeof(float)),
                "cudaMalloc(workspace)");
        if (buf_ != nullptr) {
            cudaFree(buf_);
        }
        buf_ = fresh;
        elems_ = elems;
    }

    cublasHandle_t handle() const { return handle_; }
    float* A() { return buf_; }
    float* B() { return buf_ + elems_; }
    float* C() { return buf_ + 2 * elems_; }

private:
    cublasHandle_t handle_ = nullptr;
    float* buf_ = nullptr;
    std::size_t elems_ = 0;
};

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0) {
        return {};
    }

    const std::size_t total = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    if (a.size() != total || b.size() != total) {
        throw std::invalid_argument("GemmCUBLAS: matrix size mismatch");
    }

    const std::size_t bytes = total * sizeof(float);

    static thread_local BlasWorkspace ws;
    ws.ensure(total);
    float* dA = ws.A();
    float* dB = ws.B();
    float* dC = ws.C();

    auto outFuture = std::async(std::launch::async, [total] { return std::vector<float>(total); });

    ok_cuda(cudaMemcpyAsync(dA, a.data(), bytes, cudaMemcpyHostToDevice, 0),
            "cudaMemcpyAsync(A)");
    ok_cuda(cudaMemcpyAsync(dB, b.data(), bytes, cudaMemcpyHostToDevice, 0),
            "cudaMemcpyAsync(B)");

    const float alpha = 1.0f;
    const float beta = 0.0f;

    ok_blas(cublasSgemm(ws.handle(),
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        n, n, n,
                        &alpha,
                        dB, n,
                        dA, n,
                        &beta,
                        dC, n),
            "cublasSgemm");

    ok_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<float> result = outFuture.get();
    ok_cuda(cudaMemcpyAsync(result.data(), dC, bytes, cudaMemcpyDeviceToHost, 0),
            "cudaMemcpyAsync(C)");
    ok_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    return result;
}
#include "gemm_cublas.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstddef>
#include <stdexcept>

namespace {

void CheckCUDA(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void CheckCUBLAS(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS operation failed");
}

struct DeviceBuffer {
    float* ptr = nullptr;

    explicit DeviceBuffer(std::size_t bytes) {
        CheckCUDA(cudaMalloc(
            reinterpret_cast<void**>(&ptr), bytes));
    }

    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct CublasHandle {
    cublasHandle_t handle = nullptr;

    CublasHandle() {
        CheckCUBLAS(cublasCreate(&handle));
    }

    ~CublasHandle() {
        if (handle) cublasDestroy(handle);
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;
};

}

std::vector<float> GemmCUBLAS(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int n) {

    if (n < 0)
        throw std::invalid_argument("Negative size");

    const std::size_t count = std::size_t(n) * n;

    if (a.size() != count || b.size() != count)
        throw std::invalid_argument("Invalid matrix size");

    if (n == 0) return {};

    const std::size_t bytes = count * sizeof(float);

    CublasHandle blas;
    DeviceBuffer da(bytes), db(bytes), dc(bytes);

    CheckCUDA(cudaMemcpy(da.ptr, a.data(), bytes,
                         cudaMemcpyHostToDevice));
    CheckCUDA(cudaMemcpy(db.ptr, b.data(), bytes,
                         cudaMemcpyHostToDevice));

    const float alpha = 1.0f;
    const float beta = 0.0f;

    CheckCUBLAS(cublasSgemm(
        blas.handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        n, n, n,
        &alpha,
        db.ptr, n,
        da.ptr, n,
        &beta,
        dc.ptr, n
    ));

    std::vector<float> result(count);

    CheckCUDA(cudaMemcpy(result.data(), dc.ptr, bytes,
                         cudaMemcpyDeviceToHost));

    return result;
}
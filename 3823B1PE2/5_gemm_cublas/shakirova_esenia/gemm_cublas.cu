#include "gemm_cublas.h"
#include <cublas_v2.h>

#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>

namespace {
void Check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer {
    explicit DeviceBuffer(std::size_t bytes) { Check(cudaMalloc(&data, bytes)); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    float* data = nullptr;
};
}

namespace {
void CheckBlas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS operation failed");
}

struct Handle {
    Handle() { CheckBlas(cublasCreate(&value)); }
    ~Handle() { cublasDestroy(value); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    cublasHandle_t value;
};
}

std::vector<float> GemmCUBLAS(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0 || a.size() != std::size_t(n) * n || a.size() != b.size())
        throw std::invalid_argument("Invalid matrix dimensions");
    if (n == 0) return {};
    std::vector<float> result(a.size());
    auto bytes = a.size() * sizeof(float);
    DeviceBuffer left(bytes), right(bytes), output(bytes);
    Handle handle;
    Check(cudaMemcpy(left.data, a.data(), bytes, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(right.data, b.data(), bytes, cudaMemcpyHostToDevice));
    const float alpha = 1, beta = 0;
    CheckBlas(cublasSgemm(handle.value, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                          &alpha, right.data, n, left.data, n, &beta, output.data, n));
    Check(cudaMemcpy(result.data(), output.data, bytes, cudaMemcpyDeviceToHost));
    return result;
}

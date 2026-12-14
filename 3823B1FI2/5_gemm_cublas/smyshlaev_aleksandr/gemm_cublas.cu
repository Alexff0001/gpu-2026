#include "gemm_cublas.h"
#include <cstddef>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {

void CheckCUDA(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float *data = nullptr;
    std::size_t capacity = 0;

    ~DeviceBuffer() { cudaFree(data); }

    void Reserve(std::size_t count) {
        if (count <= capacity)
            return;
        float *next = nullptr;
        CheckCUDA(cudaMalloc(reinterpret_cast<void **>(&next), count * sizeof(float)));
        cudaFree(data);
        data = next;
        capacity = count;
    }
};

void CheckCUBLAS(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS error: " + std::to_string(static_cast<int>(status)));
    }
}

struct CublasHandle {
    cublasHandle_t handle = nullptr;
    CublasHandle() { CheckCUBLAS(cublasCreate(&handle)); }
    ~CublasHandle() { cublasDestroy(handle); }
};

} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float> &a, const std::vector<float> &b, int n) {

    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("Expected two n*n matrices and n >= 0");
    }
    if (n == 0)
        return {};
    static thread_local DeviceBuffer device_a, device_b, device_c;
    device_a.Reserve(a.size());
    device_b.Reserve(b.size());
    device_c.Reserve(a.size());
    const std::size_t bytes = a.size() * sizeof(float);
    CheckCUDA(cudaMemcpy(device_a.data, a.data(), bytes, cudaMemcpyHostToDevice));
    CheckCUDA(cudaMemcpy(device_b.data, b.data(), bytes, cudaMemcpyHostToDevice));
    static thread_local CublasHandle context;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // Row-major C = A*B is column-major C^T = B^T*A^T: swap A and B.
    CheckCUBLAS(cublasSgemm(context.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
                            device_b.data, n, device_a.data, n, &beta, device_c.data, n));
    std::vector<float> result(a.size());
    CheckCUDA(cudaMemcpy(result.data(), device_c.data, bytes, cudaMemcpyDeviceToHost));
    return result;
}

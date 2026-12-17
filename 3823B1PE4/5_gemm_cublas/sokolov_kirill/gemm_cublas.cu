#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>

namespace {

void Check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float* data = nullptr;
    std::size_t capacity = 0;
    int device = -1;

    ~DeviceBuffer() {
        if (data) {
            cudaFree(data);
        }
    }

    void Reserve(std::size_t count) {
        int current;
        Check(cudaGetDevice(&current));
        if (device == current && count <= capacity) {
            return;
        }
        if (data) {
            Check(cudaFree(data));
            data = nullptr;
            capacity = 0;
        }
        Check(cudaMalloc(&data, count * sizeof(float)));
        device = current;
        capacity = count;
    }
};

void Validate(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0 || a.size() != std::size_t(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("Invalid matrix dimensions");
    }
}

void Check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(cublasGetStatusString(status));
    }
}

struct GemmState {
    DeviceBuffer buffer;
    cublasHandle_t handle = nullptr;
    int device = -1;

    ~GemmState() {
        if (handle) {
            cublasDestroy(handle);
        }
    }

    void Reserve(std::size_t count) {
        buffer.Reserve(count);
        if (!handle || device != buffer.device) {
            if (handle) {
                Check(cublasDestroy(handle));
                handle = nullptr;
            }
            Check(cublasCreate(&handle));
            device = buffer.device;
        }
    }
};

}

std::vector<float> GemmCUBLAS(const std::vector<float>& a, const std::vector<float>& b, int n) {
    Validate(a, b, n);
    if (n == 0) {
        return {};
    }

    const std::size_t count = a.size();
    const std::size_t bytes = count * sizeof(float);
    thread_local GemmState state;
    state.Reserve(3 * count);
    float* const d_a = state.buffer.data;
    float* const d_b = d_a + count;
    float* const d_c = d_b + count;
    Check(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    Check(cublasSgemm(state.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                      &alpha, d_b, n, d_a, n, &beta, d_c, n));

    std::vector<float> output(count);
    Check(cudaMemcpy(output.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    return output;
}

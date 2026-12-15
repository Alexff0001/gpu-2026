#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void CheckCUDA(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

void CheckBLAS(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

class Workspace {
public:
    Workspace() {
        try {
            CheckCUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                      "Create cuBLAS stream");
            CheckBLAS(cublasCreate(&handle), "Create cuBLAS handle");
            CheckBLAS(cublasSetStream(handle, stream), "Set cuBLAS stream");
        } catch (...) {
            Release();
            throw;
        }
    }

    ~Workspace() {
        Release();
    }

    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    void Reserve(std::size_t count) {
        if (count <= capacity) {
            return;
        }
        float* next = nullptr;
        CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&next),
                             3 * count * sizeof(float)), "Allocate matrix buffers");
        if (data) {
            cudaFree(data);
        }
        data = next;
        capacity = count;
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    float* data = nullptr;

private:
    std::size_t capacity = 0;

    void Release() noexcept {
        if (stream) cudaStreamSynchronize(stream);
        if (handle) cublasDestroy(handle);
        if (data) cudaFree(data);
        if (stream) cudaStreamDestroy(stream);
    }
};

} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                            const std::vector<float>& b,
                            int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix dimension must be nonnegative");
    }
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument("Each matrix must contain n * n elements");
    }
    if (n == 0) {
        return {};
    }
    if (count > std::numeric_limits<std::size_t>::max() / (3 * sizeof(float))) {
        throw std::length_error("Matrix buffers exceed addressable memory");
    }

    // Keep the handle and GPU allocation between calls on this host thread.
    static thread_local Workspace workspace;
    workspace.Reserve(count);
    const std::size_t bytes = count * sizeof(float);
    float* device_a = workspace.data;
    float* device_b = device_a + count;
    float* device_c = device_b + count;

    // Declare the host result outside the try block so it remains alive while
    // the catch block waits for any outstanding device-to-host copy.
    std::vector<float> result;
    try {
        CheckCUDA(cudaMemcpyAsync(device_a, a.data(), bytes,
                                  cudaMemcpyHostToDevice, workspace.stream),
                  "Copy matrix A");
        CheckCUDA(cudaMemcpyAsync(device_b, b.data(), bytes,
                                  cudaMemcpyHostToDevice, workspace.stream),
                  "Copy matrix B");

        const float alpha = 1.0f;
        const float beta = 0.0f;
        // cuBLAS sees row-major A and B as A^T and B^T. Computing B^T * A^T
        // produces (A * B)^T, which is already the requested row-major layout.
        CheckBLAS(cublasSgemm(workspace.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                              n, n, n, &alpha, device_b, n, device_a, n,
                              &beta, device_c, n), "Multiply matrices");

        result.resize(count);
        CheckCUDA(cudaMemcpyAsync(result.data(), device_c, bytes,
                                  cudaMemcpyDeviceToHost, workspace.stream),
                  "Copy result matrix");
        CheckCUDA(cudaStreamSynchronize(workspace.stream), "Wait for matrix product");
    } catch (...) {
        cudaStreamSynchronize(workspace.stream);
        throw;
    }
    return result;
}

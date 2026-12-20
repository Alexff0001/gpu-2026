#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK(call)                                         \
    do {                                                         \
        cudaError_t error = (call);                              \
        if (error != cudaSuccess) {                              \
            throw std::runtime_error(cudaGetErrorString(error)); \
        }                                                        \
    } while (false)

#define CUBLAS_CHECK(call)                                           \
    do {                                                             \
        cublasStatus_t status = (call);                              \
        if (status != CUBLAS_STATUS_SUCCESS) {                       \
            throw std::runtime_error("cuBLAS call failed");          \
        }                                                            \
    } while (false)

namespace {

struct CublasWorkspace {
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;

    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;
    float* hPinned = nullptr;

    std::size_t capacityBytes = 0;

    CublasWorkspace() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasCreate(&handle));
        CUBLAS_CHECK(cublasSetStream(handle, stream));
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    }

    ~CublasWorkspace() {
        if (stream) {
            cudaStreamSynchronize(stream);
        }
        if (handle) {
            cublasDestroy(handle);
        }
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
        if (hPinned) cudaFreeHost(hPinned);
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }

    CublasWorkspace(const CublasWorkspace&) = delete;
    CublasWorkspace& operator=(const CublasWorkspace&) = delete;

    void EnsureCapacity(std::size_t bytes) {
        if (bytes <= capacityBytes) {
            return;
        }

        if (dA) { cudaFree(dA); dA = nullptr; }
        if (dB) { cudaFree(dB); dB = nullptr; }
        if (dC) { cudaFree(dC); dC = nullptr; }
        if (hPinned) { cudaFreeHost(hPinned); hPinned = nullptr; }
        capacityBytes = 0;

        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dA), bytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dB), bytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dC), bytes));
        CUDA_CHECK(cudaHostAlloc(
            reinterpret_cast<void**>(&hPinned),
            bytes,
            cudaHostAllocDefault
        ));

        capacityBytes = bytes;
    }
};

CublasWorkspace& GetWorkspace() {
    static CublasWorkspace ws;
    return ws;
}

} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0 || (n & (n - 1)) != 0) {
        throw std::invalid_argument(
            "Matrix size must be a positive power of 2"
        );
    }

    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument(
            "Input matrix sizes do not match n * n"
        );
    }

    const std::size_t bytes = count * sizeof(float);

    CublasWorkspace& ws = GetWorkspace();
    ws.EnsureCapacity(bytes);

    CUDA_CHECK(cudaMemcpyAsync(
        ws.dA,
        a.data(),
        bytes,
        cudaMemcpyHostToDevice,
        ws.stream
    ));
    CUDA_CHECK(cudaMemcpyAsync(
        ws.dB,
        b.data(),
        bytes,
        cudaMemcpyHostToDevice,
        ws.stream
    ));

    const float alpha = 1.0f;
    const float beta = 0.0f;

    CUBLAS_CHECK(cublasSgemm(
        ws.handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        n,
        n,
        &alpha,
        ws.dB,
        n,
        ws.dA,
        n,
        &beta,
        ws.dC,
        n
    ));

    std::vector<float> output(count);

    CUDA_CHECK(cudaMemcpyAsync(
        ws.hPinned,
        ws.dC,
        bytes,
        cudaMemcpyDeviceToHost,
        ws.stream
    ));

    CUDA_CHECK(cudaStreamSynchronize(ws.stream));

    std::memcpy(output.data(), ws.hPinned, bytes);

    return output;
}
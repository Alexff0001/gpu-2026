#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void CheckCublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
    }
}

void CloseStream(cudaStream_t stream) noexcept {
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
}

}

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n < 0) {
        throw std::invalid_argument("matrix dimension must be nonnegative");
    }

    const auto dimension = static_cast<std::size_t>(n);
    constexpr std::size_t alignment = 256 / sizeof(float);
    constexpr auto max_elements = (std::numeric_limits<std::size_t>::max)() / (3 * sizeof(float));
    if (dimension != 0 && dimension > (max_elements - alignment + 1) / dimension) {
        throw std::length_error("matrices exceed the supported allocation size");
    }

    const std::size_t elements = dimension * dimension;
    if (a.size() != elements || b.size() != elements) {
        throw std::invalid_argument("both matrices must contain n*n elements");
    }
    if (elements == 0) {
        return {};
    }

    const std::size_t matrix_bytes = elements * sizeof(float);
    const std::size_t stride = ((elements + alignment - 1) / alignment) * alignment;
    float* data = nullptr;
    CheckCuda(cudaMalloc(&data, 3 * stride * sizeof(float)), "cudaMalloc");
    const std::unique_ptr<float, decltype(&cudaFree)> device_matrices(data, cudaFree);
    float* const device_a = data;
    float* const device_b = data + stride;
    float* const device_c = data + 2 * stride;

    std::vector<float> result;
    cudaStream_t stream = nullptr;
    CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&CloseStream)>
        stream_owner(stream, CloseStream);

    cublasHandle_t handle = nullptr;
    CheckCublas(cublasCreate(&handle), "cublasCreate");
    const std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, decltype(&cublasDestroy)>
        handle_owner(handle, cublasDestroy);
    CheckCublas(cublasSetStream(handle, stream), "cublasSetStream");

    CheckCuda(cudaMemcpyAsync(device_a, a.data(), matrix_bytes, cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync(a)");
    CheckCuda(cudaMemcpyAsync(device_b, b.data(), matrix_bytes, cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync(b)");

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CheckCublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
                          device_b, n, device_a, n, &beta, device_c, n),
                "cublasSgemm");

    result.resize(elements);
    CheckCuda(cudaMemcpyAsync(result.data(), device_c, matrix_bytes, cudaMemcpyDeviceToHost, stream),
              "cudaMemcpyAsync(result)");
    CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    return result;
}

#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void CheckCublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) + " failed with cuBLAS status " +
            std::to_string(static_cast<int>(status)));
    }
}

} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix dimension n must be non-negative");
    }

    const std::size_t dimension = static_cast<std::size_t>(n);
    if (dimension != 0 &&
        dimension > std::numeric_limits<std::size_t>::max() / dimension) {
        throw std::length_error("Matrix size overflows size_t");
    }

    const std::size_t element_count = dimension * dimension;
    if (a.size() != element_count || b.size() != element_count) {
        throw std::invalid_argument("Input matrix sizes must be equal to n * n");
    }

    if (element_count == 0) {
        return {};
    }

    if (element_count >
        std::numeric_limits<std::size_t>::max() / (3 * sizeof(float))) {
        throw std::length_error("Device allocation size overflows size_t");
    }

    const std::size_t matrix_bytes = element_count * sizeof(float);
    const std::size_t total_bytes = 3 * matrix_bytes;

    std::vector<float> result(element_count);

    // One allocation holds A, B and C to avoid repeated device allocations
    float* device_storage = nullptr;
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&device_storage), total_bytes),
              "cudaMalloc");

    float* device_a = device_storage;
    float* device_b = device_storage + element_count;
    float* device_c = device_storage + 2 * element_count;

    cublasHandle_t handle = nullptr;

    try {
        CheckCublas(cublasCreate(&handle), "cublasCreate");

        CheckCuda(cudaMemcpy(device_a, a.data(), matrix_bytes,
                             cudaMemcpyHostToDevice),
                  "copy matrix A to device");
        CheckCuda(cudaMemcpy(device_b, b.data(), matrix_bytes,
                             cudaMemcpyHostToDevice),
                  "copy matrix B to device");

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // Host matrices are row-major. The same memory is column-major A^T/B^T.
        // compute C^T = B^T * A^T; its memory is row-major C.
        CheckCublas(
            cublasSgemm(handle,
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        n, n, n,
                        &alpha,
                        device_b, n,
                        device_a, n,
                        &beta,
                        device_c, n),
            "cublasSgemm");

        CheckCuda(cudaMemcpy(result.data(), device_c, matrix_bytes,
                             cudaMemcpyDeviceToHost),
                  "copy result to host");

        const cublasStatus_t destroy_status = cublasDestroy(handle);
        handle = nullptr;
        CheckCublas(destroy_status, "cublasDestroy");

        const cudaError_t free_status = cudaFree(device_storage);
        device_storage = nullptr;
        CheckCuda(free_status, "cudaFree");
    } catch (...) {
        if (handle != nullptr) {
            cublasDestroy(handle);
        }
        if (device_storage != nullptr) {
            cudaFree(device_storage);
        }
        throw;
    }

    return result;
}

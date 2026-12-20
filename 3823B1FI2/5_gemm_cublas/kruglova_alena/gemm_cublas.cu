
#include "gemm_cublas.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstddef>
#include <stdexcept>
#include <string>

static void checkCuda(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            cudaGetErrorString(error)
        );
    }
}

static void checkCublas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            "cuBLAS error: " +
            std::to_string(static_cast<int>(status))
        );
    }
}

std::vector<float> GemmCUBLAS(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int n
) {
    if (n <= 0) {
        return {};
    }

    const std::size_t count =
        static_cast<std::size_t>(n) * n;

    const std::size_t bytes = count * sizeof(float);

    float* d_memory = nullptr;
    cublasHandle_t handle = nullptr;

    std::vector<float> result;

    try {
        checkCublas(cublasCreate(&handle));

        // Allocate memory for all three matrices
        checkCuda(cudaMalloc(&d_memory, 3 * bytes));

        float* d_a = d_memory;
        float* d_b = d_memory + count;
        float* d_c = d_memory + 2 * count;

        checkCuda(cudaMemcpy(
            d_a, a.data(), bytes,
            cudaMemcpyHostToDevice
        ));

        checkCuda(cudaMemcpy(
            d_b, b.data(), bytes,
            cudaMemcpyHostToDevice
        ));

        const float alpha = 1.0f;
        const float beta = 0.0f;

        checkCublas(cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            n, n, n,
            &alpha,
            d_b, n,
            d_a, n,
            &beta,
            d_c, n
        ));

        result.resize(count);

        checkCuda(cudaMemcpy(
            result.data(), d_c, bytes,
            cudaMemcpyDeviceToHost
        ));
    }
    catch (...) {
        cudaFree(d_memory);

        if (handle != nullptr) {
            cublasDestroy(handle);
        }

        throw;
    }

    cudaFree(d_memory);
    cublasDestroy(handle);

    return result;
}

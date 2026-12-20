#include "gemm_cublas.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

static void CheckCUDA(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

static void CheckCUBLAS(cublasStatus_t status)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error("cuBLAS error " + std::to_string(status));
    }
}

std::vector<float> GemmCUBLAS(const std::vector<float>& a, const std::vector<float>& b, int n)
{
    if (n <= 0)
    {
        return {};
    }

    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count)
    {
        throw std::invalid_argument("Matrix size does not match n");
    }

    const std::size_t bytes = count * sizeof(float);

    float* data = nullptr;
    CheckCUDA(cudaMalloc(&data, 3 * bytes));
    const std::unique_ptr<float, decltype(&cudaFree)> buffer(data, cudaFree);
    float* d_a = data;
    float* d_b = data + count;
    float* d_c = data + 2 * count;

    cublasHandle_t raw_handle = nullptr;
    CheckCUBLAS(cublasCreate(&raw_handle));
    const std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, decltype(&cublasDestroy)>
        handle(raw_handle, cublasDestroy);

    CheckCUDA(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CheckCUDA(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    constexpr float ALPHA = 1.0f;
    constexpr float BETA = 0.0f;
    // cuBLAS reads the row-major buffers as transposed matrices: (AB)^T = B^T A^T.
    CheckCUBLAS(cublasSgemm(handle.get(), CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                            &ALPHA, d_b, n, d_a, n, &BETA, d_c, n));

    std::vector<float> res(count);
    CheckCUDA(cudaMemcpy(res.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    return res;
}

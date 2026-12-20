#include "gemm_cublas.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Handle {
    cublasHandle_t value{};
    Handle() {
        if (cublasCreate(&value) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasCreate failed");
    }
    ~Handle() { cublasDestroy(value); }
};
}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b, int n) {
    const size_t count = static_cast<size_t>(n) * n;
    if (n < 0 || a.size() != count || b.size() != count)
        throw std::invalid_argument("Expected two n x n matrices");
    if (n == 0) return {};

    static thread_local Handle handle;
    const size_t bytes = count * sizeof(float);
    float* buffer = nullptr;
    check(cudaMalloc(&buffer, 3 * bytes));
    std::unique_ptr<float, decltype(&cudaFree)> storage(buffer, cudaFree);
    float* da = storage.get();
    float* db = da + count;
    float* dc = db + count;
    check(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));

    // Row-major arrays appear transposed to cuBLAS: C^T = B^T A^T.
    const float alpha = 1.0f, beta = 0.0f;
    if (cublasSgemm(handle.value, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                    &alpha, db, n, da, n, &beta, dc, n) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasSgemm failed");

    std::vector<float> result(count);
    check(cudaMemcpy(result.data(), dc, bytes, cudaMemcpyDeviceToHost));
    return result;
}

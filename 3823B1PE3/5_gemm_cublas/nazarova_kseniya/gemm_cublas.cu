#include "gemm_cublas.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cublas_v2.h>

namespace {
void require_cuda(cudaError_t error)
{
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

class DeviceArray {
public:
    explicit DeviceArray(size_t length) : bytes(length * sizeof(float))
    {
        require_cuda(cudaMalloc(&ptr, bytes));
    }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(ptr); }

    void upload(const float* src) const
    {
        require_cuda(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice));
    }

    void download(float* dst) const
    {
        require_cuda(cudaMemcpy(dst, ptr, bytes, cudaMemcpyDeviceToHost));
    }

    float* ptr = nullptr;
private:
    size_t bytes;
};

class Blas {
public:
    Blas()
    {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Cannot initialize cuBLAS");
    }
    ~Blas() { cublasDestroy(handle); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;

    void multiply(const float* a, const float* b, float* c, int n) const
    {
        // Column-major interpretation gives the transpose of each input.
        const float one = 1.f, zero = 0.f;
        const auto status = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                        n, n, n, &one, b, n, a, n, &zero, c, n);
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Matrix multiplication failed");
    }
private:
    cublasHandle_t handle{};
};
} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a, const std::vector<float>& b, int n)
{
    if (n < 0 || a.size() != size_t(n) * n || b.size() != a.size())
        throw std::invalid_argument("Matrix dimensions do not match");
    if (!n) return {};

    DeviceArray left(a.size()), right(b.size()), product(a.size());
    left.upload(a.data());
    right.upload(b.data());

    static thread_local Blas blas;
    blas.multiply(left.ptr, right.ptr, product.ptr, n);

    std::vector<float> output(a.size());
    product.download(output.data());
    return output;
}

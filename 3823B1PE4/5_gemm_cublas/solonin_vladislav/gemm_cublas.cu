#include "gemm_cublas.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace {
void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : bytes_(count * sizeof(float)) {
        check_cuda(cudaMalloc(&data_, bytes_));
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* data() const { return data_; }
    void upload(const std::vector<float>& source) const {
        check_cuda(cudaMemcpy(data_, source.data(), bytes_, cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& destination) const {
        check_cuda(cudaMemcpy(destination.data(), data_, bytes_, cudaMemcpyDeviceToHost));
    }
private:
    float* data_ = nullptr;
    std::size_t bytes_;
};

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(cublasGetStatusString(status));
    }
}

class BlasHandle {
public:
    BlasHandle() { check_blas(cublasCreate(&handle)); }
    ~BlasHandle() { cublasDestroy(handle); }
    BlasHandle(const BlasHandle&) = delete;
    BlasHandle& operator=(const BlasHandle&) = delete;

    cublasHandle_t handle = nullptr;
};
} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                                 const std::vector<float>& b, int n) {
    if (n < 0) throw std::invalid_argument("Negative matrix size");
    const auto count = std::size_t(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument("Both matrices must have n*n elements");
    }
    if (count == 0) return {};

    std::vector<float> output(count);
    DeviceBuffer left(count);
    DeviceBuffer right(count);
    DeviceBuffer result(count);
    left.upload(a);
    right.upload(b);
    const BlasHandle blas;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // Row-major A * B is column-major B^T * A^T over the same buffers.
    check_blas(cublasSgemm(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                           &alpha, right.data(), n, left.data(), n, &beta, result.data(), n));
    result.download(output);
    return output;
}

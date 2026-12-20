#include "gemm_cublas.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstddef>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) + ": cuBLAS error " +
            std::to_string(static_cast<int>(status)));
    }
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    void ensure(std::size_t n) {
        if (n <= capacity_) {
            return;
        }

        float* newPtr = nullptr;

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&newPtr),
                n * sizeof(float)),
            "cudaMalloc");

        if (ptr_ != nullptr) {
            const cudaError_t error = cudaFree(ptr_);

            if (error != cudaSuccess) {
                cudaFree(newPtr);
                check_cuda(error, "cudaFree");
            }
        }

        ptr_ = newPtr;
        capacity_ = n;
    }

    float* get() const {
        return ptr_;
    }

private:
    float* ptr_ = nullptr;
    std::size_t capacity_ = 0;
};

class CublasHandle {
public:
    CublasHandle() {
        check_cublas(cublasCreate(&handle_), "cublasCreate");
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    ~CublasHandle() {
        if (handle_ != nullptr) {
            cublasDestroy(handle_);
        }
    }

    cublasHandle_t get() const {
        return handle_;
    }

private:
    cublasHandle_t handle_ = nullptr;
};

}  // namespace

std::vector<float> GemmCUBLAS(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int n) {

    if (n < 0) {
        throw std::invalid_argument("Matrix size cannot be negative");
    }

    if (n == 0) {
        return {};
    }

    const std::size_t size = static_cast<std::size_t>(n);

    if (size > std::numeric_limits<std::size_t>::max() / size) {
        throw std::overflow_error("Matrix size is too large");
    }

    const std::size_t matrixSize = size * size;

    if (matrixSize >
        std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::overflow_error("Matrix memory size is too large");
    }

    if (a.size() != matrixSize || b.size() != matrixSize) {
        throw std::invalid_argument("Invalid matrix dimensions");
    }

    std::vector<float> c(matrixSize);

    static std::mutex resourceMutex;
    static DeviceBuffer deviceA;
    static DeviceBuffer deviceB;
    static DeviceBuffer deviceC;
    static CublasHandle handle;

    const std::lock_guard<std::mutex> lock(resourceMutex);

    deviceA.ensure(matrixSize);
    deviceB.ensure(matrixSize);
    deviceC.ensure(matrixSize);

    const std::size_t bytes = matrixSize * sizeof(float);

    check_cuda(
        cudaMemcpy(
            deviceA.get(),
            a.data(),
            bytes,
            cudaMemcpyHostToDevice),
        "cudaMemcpy deviceA");

    check_cuda(
        cudaMemcpy(
            deviceB.get(),
            b.data(),
            bytes,
            cudaMemcpyHostToDevice),
        "cudaMemcpy deviceB");

    const float alpha = 1.0f;
    const float beta = 0.0f;

    check_cublas(
        cublasSgemm(
            handle.get(),
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            n,
            n,
            n,
            &alpha,
            deviceB.get(),
            n,
            deviceA.get(),
            n,
            &beta,
            deviceC.get(),
            n),
        "cublasSgemm");

    check_cuda(
        cudaDeviceSynchronize(),
        "cudaDeviceSynchronize");

    check_cuda(
        cudaMemcpy(
            c.data(),
            deviceC.get(),
            bytes,
            cudaMemcpyDeviceToHost),
        "cudaMemcpy result");

    return c;
}

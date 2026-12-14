#include "gemm_cublas.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

constexpr float ALPHA_ONE = 1.0f;
constexpr float BETA_ZERO = 0.0f;

void VerifyCudaStatus(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA failure [") + context + "]: "
                                 + cudaGetErrorString(status));
    }
}

void VerifyCublasStatus(cublasStatus_t status, const char* context) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS failure [") + context + "]: code "
                                 + std::to_string(static_cast<int>(status)));
    }
}

struct GpuMemorySlot {
    float* gpu_ptr = nullptr;
    std::size_t slot_capacity = 0;

    void Resize(std::size_t new_size) {
        if (new_size > slot_capacity) {
            if (gpu_ptr) VerifyCudaStatus(cudaFree(gpu_ptr), "free old slot");
            VerifyCudaStatus(cudaMalloc(reinterpret_cast<void**>(&gpu_ptr),
                                        new_size * sizeof(float)),
                             "allocate slot");
            slot_capacity = new_size;
        }
    }

    ~GpuMemorySlot() {
        if (gpu_ptr) cudaFree(gpu_ptr);
    }
};

cublasHandle_t& ObtainBlasHandle() {
    static cublasHandle_t blas_handle = nullptr;
    if (blas_handle == nullptr) {
        VerifyCublasStatus(cublasCreate(&blas_handle), "create handle");
        VerifyCublasStatus(cublasSetPointerMode(blas_handle, CUBLAS_POINTER_MODE_HOST),
                           "set pointer mode");
    }
    return blas_handle;
}

} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    const std::size_t elem_count =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(n);

    std::vector<float> result_matrix;
    std::thread host_alloc([&result_matrix, elem_count]() {
        result_matrix.resize(elem_count);
    });

    if (elem_count == 0) {
        host_alloc.join();
        return result_matrix;
    }

    static GpuMemorySlot gpu_mat_a;
    static GpuMemorySlot gpu_mat_b;
    static GpuMemorySlot gpu_mat_c;

    gpu_mat_a.Resize(elem_count);
    gpu_mat_b.Resize(elem_count);
    gpu_mat_c.Resize(elem_count);

    const std::size_t mem_size = elem_count * sizeof(float);

    VerifyCudaStatus(cudaMemcpyAsync(gpu_mat_a.gpu_ptr, a.data(), mem_size,
                                     cudaMemcpyHostToDevice, 0),
                     "upload A");
    VerifyCudaStatus(cudaMemcpyAsync(gpu_mat_b.gpu_ptr, b.data(), mem_size,
                                     cudaMemcpyHostToDevice, 0),
                     "upload B");

    cublasHandle_t blas_handle = ObtainBlasHandle();

    VerifyCublasStatus(cublasSgemm(blas_handle,
                                   CUBLAS_OP_N, CUBLAS_OP_N,
                                   n, n, n,
                                   &ALPHA_ONE,
                                   gpu_mat_b.gpu_ptr, n,
                                   gpu_mat_a.gpu_ptr, n,
                                   &BETA_ZERO,
                                   gpu_mat_c.gpu_ptr, n),
                       "sgemm call");

    host_alloc.join();

    VerifyCudaStatus(cudaMemcpyAsync(result_matrix.data(), gpu_mat_c.gpu_ptr,
                                     mem_size, cudaMemcpyDeviceToHost, 0),
                     "download C");

    VerifyCudaStatus(cudaDeviceSynchronize(), "device sync");

    return result_matrix;
}

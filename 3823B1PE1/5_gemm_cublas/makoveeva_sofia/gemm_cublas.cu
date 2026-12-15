#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace {

// Handle, stream and device memory are created once and reused between calls.
class CublasContext {
public:
    static CublasContext& Get() {
        static CublasContext ctx;
        return ctx;
    }

    CublasContext(const CublasContext&) = delete;
    CublasContext& operator=(const CublasContext&) = delete;

    cublasHandle_t Handle() const { return handle_; }
    cudaStream_t Stream() const { return stream_; }

    // One device slab for A, B and C; it grows only when a bigger matrix arrives.
    float* Workspace(std::size_t elems_per_matrix) {
        if (elems_per_matrix > capacity_) {
            if (slab_ != nullptr) {
                cudaFree(slab_);
            }
            cudaMalloc(reinterpret_cast<void**>(&slab_),
                       3 * elems_per_matrix * sizeof(float));
            capacity_ = elems_per_matrix;
        }
        return slab_;
    }

private:
    CublasContext() {
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        cublasCreate(&handle_);
        cublasSetStream(handle_, stream_);
    }

    cublasHandle_t handle_ = nullptr;
    cudaStream_t stream_ = nullptr;
    float* slab_ = nullptr;
    std::size_t capacity_ = 0;
};

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0) {
        return {};
    }

    const std::size_t count = static_cast<std::size_t>(n) * n;
    CublasContext& ctx = CublasContext::Get();
    cudaStream_t stream = ctx.Stream();

    float* dev_a = ctx.Workspace(count);
    float* dev_b = dev_a + count;
    float* dev_c = dev_b + count;

    cublasSetVectorAsync(static_cast<int>(count), sizeof(float), a.data(), 1, dev_a, 1, stream);
    cublasSetVectorAsync(static_cast<int>(count), sizeof(float), b.data(), 1, dev_b, 1, stream);

    // cuBLAS is column-major: a row-major matrix read by columns is its transpose.
    // C = A * B  <=>  C^T = B^T * A^T, so passing B first gives C^T in column-major,
    // which is exactly C in row-major. No explicit transpose is needed.
    const float one = 1.0f;
    const float zero = 0.0f;
    cublasSgemm(ctx.Handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                n, n, n,
                &one,
                dev_b, n,
                dev_a, n,
                &zero,
                dev_c, n);

    // The host buffer is allocated (and zero-filled) while the GPU runs the GEMM.
    std::vector<float> result(count);

    cublasGetVectorAsync(static_cast<int>(count), sizeof(float), dev_c, 1, result.data(), 1, stream);
    cudaStreamSynchronize(stream);
    return result;
}

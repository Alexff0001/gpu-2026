#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace {

void CheckCuda(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

void CheckCublas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS error: %d\n", static_cast<int>(status));
        std::exit(1);
    }
}

class CublasState {
public:
    static CublasState& Get() {
        static CublasState state;
        return state;
    }

    CublasState(const CublasState&) = delete;
    CublasState& operator=(const CublasState&) = delete;

    cublasHandle_t handle() const { return handle_; }
    cudaStream_t stream() const { return stream_; }

    float* Reserve(std::size_t per_matrix) {
        if (per_matrix > capacity_) {
            if (slab_ != nullptr) {
                CheckCuda(cudaFree(slab_));
            }
            CheckCuda(cudaMalloc(reinterpret_cast<void**>(&slab_),
                                 3 * per_matrix * sizeof(float)));
            capacity_ = per_matrix;
        }
        return slab_;
    }

private:
    CublasState() {
        CheckCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        CheckCublas(cublasCreate(&handle_));
        CheckCublas(cublasSetStream(handle_, stream_));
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
    const std::size_t bytes = count * sizeof(float);
    CublasState& state = CublasState::Get();
    cudaStream_t stream = state.stream();

    float* d_a = state.Reserve(count);
    float* d_b = d_a + count;
    float* d_c = d_b + count;

    CheckCuda(cudaMemcpyAsync(d_a, a.data(), bytes, cudaMemcpyHostToDevice, stream));
    CheckCuda(cudaMemcpyAsync(d_b, b.data(), bytes, cudaMemcpyHostToDevice, stream));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CheckCublas(cublasSgemm(state.handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                            n, n, n, &alpha,
                            d_b, n,
                            d_a, n,
                            &beta,
                            d_c, n));

    std::vector<float> c(count);
    CheckCuda(cudaMemcpyAsync(c.data(), d_c, bytes, cudaMemcpyDeviceToHost, stream));
    CheckCuda(cudaStreamSynchronize(stream));
    return c;
}

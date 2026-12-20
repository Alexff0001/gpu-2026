#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace {

class BuferUstroystva {
public:
    float* ukazatel = nullptr;
    std::size_t emkost_bayt = 0;

    float* Poluchit(std::size_t trebuetsya_bayt) {
        if (trebuetsya_bayt > emkost_bayt) {
            if (ukazatel != nullptr) {
                cudaFree(ukazatel);
            }
            cudaMalloc(&ukazatel, trebuetsya_bayt);
            emkost_bayt = trebuetsya_bayt;
        }
        return ukazatel;
    }

    ~BuferUstroystva() {
        if (ukazatel != nullptr) {
            cudaFree(ukazatel);
        }
    }
};

class HandleCublas {
public:
    cublasHandle_t handle = nullptr;

    HandleCublas() {
        cublasCreate(&handle);
    }

    ~HandleCublas() {
        if (handle != nullptr) {
            cublasDestroy(handle);
        }
    }
};

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n <= 0 || a.empty() || b.empty()) {
        return {};
    }

    const std::size_t chislo_elementov = static_cast<std::size_t>(n) * n;
    const std::size_t razmer_matricy_bayt = chislo_elementov * sizeof(float);

    static BuferUstroystva bufer;
    static HandleCublas handle_cublas;

    float* a_ustroystvo = bufer.Poluchit(razmer_matricy_bayt * 3);
    float* b_ustroystvo = a_ustroystvo + chislo_elementov;
    float* c_ustroystvo = b_ustroystvo + chislo_elementov;

    cudaMemcpyAsync(a_ustroystvo, a.data(), razmer_matricy_bayt,
                    cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(b_ustroystvo, b.data(), razmer_matricy_bayt,
                    cudaMemcpyHostToDevice, 0);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasSgemm(handle_cublas.handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                n, n, n,
                &alpha,
                b_ustroystvo, n,
                a_ustroystvo, n,
                &beta,
                c_ustroystvo, n);

    std::vector<float> c(chislo_elementov);
    cudaMemcpy(c.data(), c_ustroystvo, razmer_matricy_bayt,
               cudaMemcpyDeviceToHost);

    return c;
}
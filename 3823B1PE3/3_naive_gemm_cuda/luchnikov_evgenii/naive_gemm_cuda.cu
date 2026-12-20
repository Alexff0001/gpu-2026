#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

__global__ void gemm_vectornoe_yadro(const float* __restrict__ matrica_a,
                                     const float* __restrict__ matrica_b,
                                     float* __restrict__ matrica_c,
                                     int razmer) {
    const int stolbec_vektor = blockIdx.x * blockDim.x + threadIdx.x;
    const int stroka = blockIdx.y * blockDim.y + threadIdx.y;
    const int chislo_vektorov = razmer >> 2;

    if (stroka >= razmer || stolbec_vektor >= chislo_vektorov) {
        return;
    }

    float4 summa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const float* __restrict__ stroka_a =
        matrica_a + static_cast<std::size_t>(stroka) * razmer;
    const float4* __restrict__ vektor_b =
        reinterpret_cast<const float4*>(matrica_b);

#pragma unroll 8
    for (int k = 0; k < razmer; ++k) {
        const float znach_a = stroka_a[k];
        const float4 znach_b =
            vektor_b[static_cast<std::size_t>(k) * chislo_vektorov + stolbec_vektor];

        summa.x += znach_a * znach_b.x;
        summa.y += znach_a * znach_b.y;
        summa.z += znach_a * znach_b.z;
        summa.w += znach_a * znach_b.w;
    }

    float4* __restrict__ vektor_c = reinterpret_cast<float4*>(matrica_c);
    vektor_c[static_cast<std::size_t>(stroka) * chislo_vektorov + stolbec_vektor] = summa;
}

__global__ void gemm_skalyarnoe_yadro(const float* __restrict__ matrica_a,
                                      const float* __restrict__ matrica_b,
                                      float* __restrict__ matrica_c,
                                      int razmer) {
    const int stolbec = blockIdx.x * blockDim.x + threadIdx.x;
    const int stroka = blockIdx.y * blockDim.y + threadIdx.y;

    if (stroka >= razmer || stolbec >= razmer) {
        return;
    }

    float summa = 0.0f;
    for (int k = 0; k < razmer; ++k) {
        summa += matrica_a[stroka * razmer + k] * matrica_b[k * razmer + stolbec];
    }
    matrica_c[stroka * razmer + stolbec] = summa;
}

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

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0 || a.empty() || b.empty()) {
        return {};
    }

    const std::size_t chislo_elementov = static_cast<std::size_t>(n) * n;
    const std::size_t razmer_matricy_bayt = chislo_elementov * sizeof(float);

    static BuferUstroystva bufer;
    float* a_ustroystvo = bufer.Poluchit(razmer_matricy_bayt * 3);
    float* b_ustroystvo = a_ustroystvo + chislo_elementov;
    float* c_ustroystvo = b_ustroystvo + chislo_elementov;

    cudaMemcpyAsync(a_ustroystvo, a.data(), razmer_matricy_bayt,
                    cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(b_ustroystvo, b.data(), razmer_matricy_bayt,
                    cudaMemcpyHostToDevice, 0);

    if (n >= 4) {
        const int chislo_vektorov = n >> 2;
        constexpr int kBlokX = 32;
        constexpr int kBlokY = 8;
        const dim3 blok(kBlokX, kBlokY);
        const dim3 setka((chislo_vektorov + kBlokX - 1) / kBlokX,
                         (n + kBlokY - 1) / kBlokY);

        gemm_vectornoe_yadro<<<setka, blok, 0, 0>>>(
            a_ustroystvo, b_ustroystvo, c_ustroystvo, n);
    } else {
        const dim3 blok(n, n);
        const dim3 setka(1, 1);
        gemm_skalyarnoe_yadro<<<setka, blok, 0, 0>>>(
            a_ustroystvo, b_ustroystvo, c_ustroystvo, n);
    }

    std::vector<float> c(chislo_elementov);
    cudaMemcpy(c.data(), c_ustroystvo, razmer_matricy_bayt,
               cudaMemcpyDeviceToHost);

    return c;
}
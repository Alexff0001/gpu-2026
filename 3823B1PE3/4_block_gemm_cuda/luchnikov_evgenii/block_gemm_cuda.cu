#include "block_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int kStrokTayla = 32;
constexpr int kStolbcovTayla = 64;
constexpr int kStrokBloka = 8;
constexpr int kStolbcovBloka = 32;

__global__ void blokovoe_gemm_yadro_32x64(const float* __restrict__ matrica_a,
                                          const float* __restrict__ matrica_b,
                                          float* __restrict__ matrica_c,
                                          int razmer) {
    __shared__ float tayl_a[kStrokTayla][kStolbcovTayla + 1];
    __shared__ float tayl_b[kStolbcovTayla][kStrokTayla + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int blok_stroka = blockIdx.y * kStrokTayla;
    const int blok_stolbec = blockIdx.x * kStolbcovTayla;

    float summa[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        summa[i][0] = 0.0f;
        summa[i][1] = 0.0f;
    }

    const int chislo_taylov = razmer / kStolbcovTayla;

    for (int t = 0; t < chislo_taylov; ++t) {
        const int smeshchenie_tayla = t * kStolbcovTayla;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lokalnaya_stroka = ty + i * kStrokBloka;
            const int globalnaya_stroka = blok_stroka + lokalnaya_stroka;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int lokalnyy_stolbec = tx + j * kStolbcovBloka;
                tayl_a[lokalnaya_stroka][lokalnyy_stolbec] =
                    matrica_a[static_cast<std::size_t>(globalnaya_stroka) * razmer +
                              (smeshchenie_tayla + lokalnyy_stolbec)];
            }
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lokalnaya_stroka_b = ty + i * kStrokBloka;
            tayl_b[lokalnaya_stroka_b][tx] =
                matrica_b[static_cast<std::size_t>(smeshchenie_tayla + lokalnaya_stroka_b) * razmer +
                          (blok_stolbec + tx)];
        }

        __syncthreads();

#pragma unroll 8
        for (int k = 0; k < kStolbcovTayla; ++k) {
            const float b0 = tayl_b[k][tx];
            const float b1 = tayl_b[k][tx + kStolbcovBloka];

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float znachenie_a = tayl_a[ty + i * kStrokBloka][k];
                summa[i][0] = fmaf(znachenie_a, b0, summa[i][0]);
                summa[i][1] = fmaf(znachenie_a, b1, summa[i][1]);
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int stroka = blok_stroka + ty + i * kStrokBloka;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int stolbec = blok_stolbec + tx + j * kStolbcovBloka;
            matrica_c[static_cast<std::size_t>(stroka) * razmer + stolbec] = summa[i][j];
        }
    }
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

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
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

    if (n >= kStolbcovTayla) {
        const dim3 blok(kStolbcovBloka, kStrokBloka);
        const dim3 setka(n / kStolbcovTayla, n / kStrokTayla);
        blokovoe_gemm_yadro_32x64<<<setka, blok, 0, 0>>>(
            a_ustroystvo, b_ustroystvo, c_ustroystvo, n);
    }

    std::vector<float> c(chislo_elementov);
    cudaMemcpy(c.data(), c_ustroystvo, razmer_matricy_bayt,
               cudaMemcpyDeviceToHost);

    return c;
}
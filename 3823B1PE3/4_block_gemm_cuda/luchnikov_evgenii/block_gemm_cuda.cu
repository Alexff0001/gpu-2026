#include "block_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kRazmerTayla = 32;
constexpr int kStrokBloka = 8;

__global__ void blokovoe_gemm_yadro_32(const float* __restrict__ matrica_a,
                                       const float* __restrict__ matrica_b,
                                       float* __restrict__ matrica_c,
                                       int razmer) {
    __shared__ float tayl_a[kRazmerTayla][kRazmerTayla + 1];
    __shared__ float tayl_b[kRazmerTayla][kRazmerTayla + 1];

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7

    const int blok_stroka = blockIdx.y * kRazmerTayla;
    const int blok_stolbec = blockIdx.x * kRazmerTayla;
    const int stolbec = blok_stolbec + tx;

    float summa[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int chislo_taylov = razmer / kRazmerTayla;
    for (int t = 0; t < chislo_taylov; ++t) {
        const int smeshchenie_tayla = t * kRazmerTayla;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lokalnaya_stroka = ty + i * kStrokBloka;
            tayl_a[lokalnaya_stroka][tx] =
                matrica_a[static_cast<std::size_t>(blok_stroka + lokalnaya_stroka) * razmer +
                          (smeshchenie_tayla + tx)];
            tayl_b[lokalnaya_stroka][tx] =
                matrica_b[static_cast<std::size_t>(smeshchenie_tayla + lokalnaya_stroka) * razmer +
                          stolbec];
        }

        __syncthreads();

#pragma unroll
        for (int k = 0; k < kRazmerTayla; ++k) {
            const float znachenie_b = tayl_b[k][tx];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                summa[i] = fmaf(tayl_a[ty + i * kStrokBloka][k], znachenie_b, summa[i]);
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int stroka = blok_stroka + ty + i * kStrokBloka;
        matrica_c[static_cast<std::size_t>(stroka) * razmer + stolbec] = summa[i];
    }
}

template <int RAZMER_TAYLA>
__global__ void blokovoe_gemm_malenkoe_yadro(const float* __restrict__ matrica_a,
                                             const float* __restrict__ matrica_b,
                                             float* __restrict__ matrica_c,
                                             int razmer) {
    __shared__ float tayl_a[RAZMER_TAYLA][RAZMER_TAYLA + 1];
    __shared__ float tayl_b[RAZMER_TAYLA][RAZMER_TAYLA + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    tayl_a[ty][tx] = matrica_a[ty * razmer + tx];
    tayl_b[ty][tx] = matrica_b[ty * razmer + tx];
    __syncthreads();

    float summa = 0.0f;
#pragma unroll
    for (int k = 0; k < RAZMER_TAYLA; ++k) {
        summa = fmaf(tayl_a[ty][k], tayl_b[k][tx], summa);
    }

    matrica_c[ty * razmer + tx] = summa;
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

    if (n >= kRazmerTayla) {
        const dim3 blok(kRazmerTayla, kStrokBloka);  // 32 x 8
        const dim3 setka(n / kRazmerTayla, n / kRazmerTayla);
        blokovoe_gemm_yadro_32<<<setka, blok, 0, 0>>>(
            a_ustroystvo, b_ustroystvo, c_ustroystvo, n);
    } else if (n == 16) {
        blokovoe_gemm_malenkoe_yadro<16><<<1, dim3(16, 16), 0, 0>>>(
            a_ustroystvo, b_ustroystvo, c_ustroystvo, n);
    } else if (n == 8) {
        blokovoe_gemm_malenkoe_yadro<8><<<1, dim3(8, 8), 0, 0>>>(
            a_ustroystvo, b_ustroystvo, c_ustroystvo, n);
    } else if (n == 4) {
        blokovoe_gemm_malenkoe_yadro<4><<<1, dim3(4, 4), 0, 0>>>(
            a_ustroystvo, b_ustroystvo, c_ustroystvo, n);
    } else if (n == 2) {
        blokovoe_gemm_malenkoe_yadro<2><<<1, dim3(2, 2), 0, 0>>>(
            a_ustroystvo, b_ustroystvo, c_ustroystvo, n);
    } else {
        blokovoe_gemm_malenkoe_yadro<1><<<1, dim3(1, 1), 0, 0>>>(
            a_ustroystvo, b_ustroystvo, c_ustroystvo, n);
    }

    std::vector<float> c(chislo_elementov);
    cudaMemcpy(c.data(), c_ustroystvo, razmer_matricy_bayt,
               cudaMemcpyDeviceToHost);

    return c;
}
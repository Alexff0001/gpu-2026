#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <cfloat>
#include <cstddef>

namespace {

constexpr int kMaksRazmerBloka = 256;
constexpr int kMaksChiselShared = 11264;

__device__ __forceinline__ float redukciya_maksimuma_v_warp(float znachenie) {
#pragma unroll
    for (int smeshchenie = 16; smeshchenie > 0; smeshchenie >>= 1) {
        znachenie = fmaxf(znachenie,
                          __shfl_down_sync(0xffffffff, znachenie, smeshchenie));
    }
    return znachenie;
}

__device__ __forceinline__ float redukciya_summy_v_warp(float znachenie) {
#pragma unroll
    for (int smeshchenie = 16; smeshchenie > 0; smeshchenie >>= 1) {
        znachenie += __shfl_down_sync(0xffffffff, znachenie, smeshchenie);
    }
    return znachenie;
}

__device__ __forceinline__ float redukciya_maksimuma_v_bloke(
        float znachenie, float* shared_redukciya) {
    const int nomer_potoka_v_warp = threadIdx.x & 31;
    const int nomer_warp = threadIdx.x >> 5;
    const int chislo_warpov = blockDim.x >> 5;

    znachenie = redukciya_maksimuma_v_warp(znachenie);
    if (nomer_potoka_v_warp == 0) {
        shared_redukciya[nomer_warp] = znachenie;
    }
    __syncthreads();

    if (nomer_warp == 0) {
        znachenie = (nomer_potoka_v_warp < chislo_warpov)
                        ? shared_redukciya[nomer_potoka_v_warp]
                        : -FLT_MAX;
        znachenie = redukciya_maksimuma_v_warp(znachenie);
        if (nomer_potoka_v_warp == 0) {
            shared_redukciya[0] = znachenie;
        }
    }
    __syncthreads();
    return shared_redukciya[0];
}

__device__ __forceinline__ float redukciya_summy_v_bloke(
        float znachenie, float* shared_redukciya) {
    const int nomer_potoka_v_warp = threadIdx.x & 31;
    const int nomer_warp = threadIdx.x >> 5;
    const int chislo_warpov = blockDim.x >> 5;

    znachenie = redukciya_summy_v_warp(znachenie);
    if (nomer_potoka_v_warp == 0) {
        shared_redukciya[nomer_warp] = znachenie;
    }
    __syncthreads();

    if (nomer_warp == 0) {
        znachenie = (nomer_potoka_v_warp < chislo_warpov)
                        ? shared_redukciya[nomer_potoka_v_warp]
                        : 0.0f;
        znachenie = redukciya_summy_v_warp(znachenie);
        if (nomer_potoka_v_warp == 0) {
            shared_redukciya[0] = znachenie;
        }
    }
    __syncthreads();
    return shared_redukciya[0];
}

__global__ void softmax_yadro_s_kash(float* __restrict__ dannye, int razmer_stroki) {
    extern __shared__ float shared_pamyat[];
    float* bufer_redukcii = shared_pamyat;
    float* kash_stroki = shared_pamyat + 32;

    const std::size_t smeshchenie_stroki =
        static_cast<std::size_t>(blockIdx.x) * razmer_stroki;
    float* ukazatel_stroki = dannye + smeshchenie_stroki;

    const int nomer_potoka = threadIdx.x;
    const int shag = blockDim.x;

    float lokalnyy_maksimum = -FLT_MAX;
    if ((razmer_stroki & 3) == 0) {
        const int chislo_vektorov = razmer_stroki >> 2;
        const float4* __restrict__ vhod_vektor =
            reinterpret_cast<const float4*>(ukazatel_stroki);
        float4* __restrict__ kash_vektor =
            reinterpret_cast<float4*>(kash_stroki);
        for (int i = nomer_potoka; i < chislo_vektorov; i += shag) {
            const float4 v = vhod_vektor[i];
            kash_vektor[i] = v;
            lokalnyy_maksimum = fmaxf(
                lokalnyy_maksimum,
                fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
            const float v = ukazatel_stroki[i];
            kash_stroki[i] = v;
            lokalnyy_maksimum = fmaxf(lokalnyy_maksimum, v);
        }
    }

    const float maksimum_stroki =
        redukciya_maksimuma_v_bloke(lokalnyy_maksimum, bufer_redukcii);

    float lokalnaya_summa = 0.0f;
    for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
        const float eksponenta = __expf(kash_stroki[i] - maksimum_stroki);
        kash_stroki[i] = eksponenta;
        lokalnaya_summa += eksponenta;
    }

    const float summa_stroki =
        redukciya_summy_v_bloke(lokalnaya_summa, bufer_redukcii);
    const float obratnaya_summa = 1.0f / summa_stroki;

    if ((razmer_stroki & 3) == 0) {
        const int chislo_vektorov = razmer_stroki >> 2;
        const float4* __restrict__ kash_vektor =
            reinterpret_cast<const float4*>(kash_stroki);
        float4* __restrict__ vyhod_vektor =
            reinterpret_cast<float4*>(ukazatel_stroki);
        for (int i = nomer_potoka; i < chislo_vektorov; i += shag) {
            float4 v = kash_vektor[i];
            v.x *= obratnaya_summa;
            v.y *= obratnaya_summa;
            v.z *= obratnaya_summa;
            v.w *= obratnaya_summa;
            vyhod_vektor[i] = v;
        }
    } else {
        for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
            ukazatel_stroki[i] = kash_stroki[i] * obratnaya_summa;
        }
    }
}

__global__ void softmax_yadro_bez_kasha(float* __restrict__ dannye, int razmer_stroki) {
    __shared__ float bufer_redukcii[32];

    const std::size_t smeshchenie_stroki =
        static_cast<std::size_t>(blockIdx.x) * razmer_stroki;
    float* ukazatel_stroki = dannye + smeshchenie_stroki;

    const int nomer_potoka = threadIdx.x;
    const int shag = blockDim.x;

    float lokalnyy_maksimum = -FLT_MAX;
    for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
        lokalnyy_maksimum = fmaxf(lokalnyy_maksimum, ukazatel_stroki[i]);
    }
    const float maksimum_stroki =
        redukciya_maksimuma_v_bloke(lokalnyy_maksimum, bufer_redukcii);

    float lokalnaya_summa = 0.0f;
    for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
        const float eksponenta = __expf(ukazatel_stroki[i] - maksimum_stroki);
        ukazatel_stroki[i] = eksponenta;
        lokalnaya_summa += eksponenta;
    }
    const float summa_stroki =
        redukciya_summy_v_bloke(lokalnaya_summa, bufer_redukcii);
    const float obratnaya_summa = 1.0f / summa_stroki;

    for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
        ukazatel_stroki[i] *= obratnaya_summa;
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

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0 || input.empty()) {
        return {};
    }

    const std::size_t obshchiy_razmer = input.size();
    const int razmer_stroki =
        static_cast<int>(obshchiy_razmer / static_cast<std::size_t>(row_count));
    if (razmer_stroki <= 0) {
        return {};
    }

    const std::size_t razmer_bayt = obshchiy_razmer * sizeof(float);

    static BuferUstroystva bufer;
    float* dannye_ustroystvo = bufer.Poluchit(razmer_bayt);

    cudaMemcpyAsync(dannye_ustroystvo, input.data(), razmer_bayt,
                    cudaMemcpyHostToDevice, 0);

    int razmer_bloka = kMaksRazmerBloka;
    if (razmer_stroki < kMaksRazmerBloka) {
        razmer_bloka = 32;
        while (razmer_bloka < razmer_stroki) {
            razmer_bloka <<= 1;
        }
    }

    if (razmer_stroki <= kMaksChiselShared) {
        const std::size_t shared_bayt =
            static_cast<std::size_t>(razmer_stroki + 32) * sizeof(float);
        softmax_yadro_s_kash<<<row_count, razmer_bloka, shared_bayt, 0>>>(
            dannye_ustroystvo, razmer_stroki);
    } else {
        softmax_yadro_bez_kasha<<<row_count, razmer_bloka, 0, 0>>>(
            dannye_ustroystvo, razmer_stroki);
    }

    std::vector<float> rezultat(obshchiy_razmer);
    cudaMemcpy(rezultat.data(), dannye_ustroystvo, razmer_bayt,
               cudaMemcpyDeviceToHost);

    return rezultat;
}
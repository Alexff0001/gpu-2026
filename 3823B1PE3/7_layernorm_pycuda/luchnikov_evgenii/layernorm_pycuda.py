import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

_CUDA_ISKHODNIK = """
#include <cuda_runtime.h>

__device__ __forceinline__ float redukciya_summy_v_warp(float znachenie) {
#pragma unroll
    for (int smeshchenie = 16; smeshchenie > 0; smeshchenie >>= 1) {
        znachenie += __shfl_down_sync(0xffffffff, znachenie, smeshchenie);
    }
    return znachenie;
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

extern "C" __global__ void layernorm_yadro_s_kash(
    float* __restrict__ dannye,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int razmer_stroki,
    float eps
) {
    extern __shared__ float shared_pamyat[];
    float* bufer_redukcii = shared_pamyat;
    float* kash_stroki = shared_pamyat + 32;

    const size_t smeshchenie_stroki =
        static_cast<size_t>(blockIdx.x) * razmer_stroki;
    float* ukazatel_stroki = dannye + smeshchenie_stroki;

    const int nomer_potoka = threadIdx.x;
    const int shag = blockDim.x;
    const float obratnaya_n = 1.0f / static_cast<float>(razmer_stroki);

    float lokalnaya_summa = 0.0f;
    if ((razmer_stroki & 3) == 0) {
        const int chislo_vektorov = razmer_stroki >> 2;
        const float4* __restrict__ vhod_vektor =
            reinterpret_cast<const float4*>(ukazatel_stroki);
        float4* __restrict__ kash_vektor =
            reinterpret_cast<float4*>(kash_stroki);
        for (int i = nomer_potoka; i < chislo_vektorov; i += shag) {
            const float4 v = vhod_vektor[i];
            kash_vektor[i] = v;
            lokalnaya_summa += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
            const float v = ukazatel_stroki[i];
            kash_stroki[i] = v;
            lokalnaya_summa += v;
        }
    }

    const float srednee =
        redukciya_summy_v_bloke(lokalnaya_summa, bufer_redukcii) * obratnaya_n;

    float lokalnaya_variansiya = 0.0f;
    if ((razmer_stroki & 3) == 0) {
        const int chislo_vektorov = razmer_stroki >> 2;
        const float4* __restrict__ kash_vektor =
            reinterpret_cast<const float4*>(kash_stroki);
        for (int i = nomer_potoka; i < chislo_vektorov; i += shag) {
            const float4 v = kash_vektor[i];
            const float d0 = v.x - srednee;
            const float d1 = v.y - srednee;
            const float d2 = v.z - srednee;
            const float d3 = v.w - srednee;
            lokalnaya_variansiya += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        }
    } else {
        for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
            const float otklonenie = kash_stroki[i] - srednee;
            lokalnaya_variansiya += otklonenie * otklonenie;
        }
    }

    const float variansiya =
        redukciya_summy_v_bloke(lokalnaya_variansiya, bufer_redukcii) * obratnaya_n;
    const float obratnoe_otklonenie = rsqrtf(variansiya + eps);

    if ((razmer_stroki & 3) == 0) {
        const int chislo_vektorov = razmer_stroki >> 2;
        const float4* __restrict__ kash_vektor =
            reinterpret_cast<const float4*>(kash_stroki);
        const float4* __restrict__ gamma_vektor =
            reinterpret_cast<const float4*>(gamma);
        const float4* __restrict__ beta_vektor =
            reinterpret_cast<const float4*>(beta);
        float4* __restrict__ vyhod_vektor =
            reinterpret_cast<float4*>(ukazatel_stroki);
        for (int i = nomer_potoka; i < chislo_vektorov; i += shag) {
            const float4 v = kash_vektor[i];
            const float4 g = gamma_vektor[i];
            const float4 b = beta_vektor[i];
            float4 vyhod;
            vyhod.x = (v.x - srednee) * obratnoe_otklonenie * g.x + b.x;
            vyhod.y = (v.y - srednee) * obratnoe_otklonenie * g.y + b.y;
            vyhod.z = (v.z - srednee) * obratnoe_otklonenie * g.z + b.z;
            vyhod.w = (v.w - srednee) * obratnoe_otklonenie * g.w + b.w;
            vyhod_vektor[i] = vyhod;
        }
    } else {
        for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
            ukazatel_stroki[i] =
                (kash_stroki[i] - srednee) * obratnoe_otklonenie * gamma[i] + beta[i];
        }
    }
}

extern "C" __global__ void layernorm_yadro_bez_kasha(
    float* __restrict__ dannye,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int razmer_stroki,
    float eps
) {
    __shared__ float bufer_redukcii[32];

    const size_t smeshchenie_stroki =
        static_cast<size_t>(blockIdx.x) * razmer_stroki;
    float* ukazatel_stroki = dannye + smeshchenie_stroki;

    const int nomer_potoka = threadIdx.x;
    const int shag = blockDim.x;
    const float obratnaya_n = 1.0f / static_cast<float>(razmer_stroki);

    float lokalnaya_summa = 0.0f;
    for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
        lokalnaya_summa += ukazatel_stroki[i];
    }
    const float srednee =
        redukciya_summy_v_bloke(lokalnaya_summa, bufer_redukcii) * obratnaya_n;

    float lokalnaya_variansiya = 0.0f;
    for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
        const float otklonenie = ukazatel_stroki[i] - srednee;
        lokalnaya_variansiya += otklonenie * otklonenie;
    }
    const float variansiya =
        redukciya_summy_v_bloke(lokalnaya_variansiya, bufer_redukcii) * obratnaya_n;
    const float obratnoe_otklonenie = rsqrtf(variansiya + eps);

    for (int i = nomer_potoka; i < razmer_stroki; i += shag) {
        ukazatel_stroki[i] =
            (ukazatel_stroki[i] - srednee) * obratnoe_otklonenie * gamma[i] + beta[i];
    }
}
"""

_MODUL = SourceModule(_CUDA_ISKHODNIK, options=["-O3"], no_extern_c=True)
_YADRO_S_KASH = _MODUL.get_function("layernorm_yadro_s_kash")
_YADRO_BEZ_KASHA = _MODUL.get_function("layernorm_yadro_bez_kasha")

_MAKS_RAZMER_BLOKA = 256
_MAKS_CHISEL_SHARED = 11264

_CASH_GPU = {
    "dannye": None,
    "razmer_dannykh_bayt": 0,
    "gamma": None,
    "beta": None,
    "razmer_parametrov_bayt": 0,
}


def _poluchit_bufery(razmer_dannykh_bayt: int, razmer_parametrov_bayt: int):
    if razmer_dannykh_bayt > _CASH_GPU["razmer_dannykh_bayt"]:
        if _CASH_GPU["dannye"] is not None:
            _CASH_GPU["dannye"].free()
        _CASH_GPU["dannye"] = cuda.mem_alloc(razmer_dannykh_bayt)
        _CASH_GPU["razmer_dannykh_bayt"] = razmer_dannykh_bayt

    if razmer_parametrov_bayt > _CASH_GPU["razmer_parametrov_bayt"]:
        if _CASH_GPU["gamma"] is not None:
            _CASH_GPU["gamma"].free()
        if _CASH_GPU["beta"] is not None:
            _CASH_GPU["beta"].free()
        _CASH_GPU["gamma"] = cuda.mem_alloc(razmer_parametrov_bayt)
        _CASH_GPU["beta"] = cuda.mem_alloc(razmer_parametrov_bayt)
        _CASH_GPU["razmer_parametrov_bayt"] = razmer_parametrov_bayt

    return _CASH_GPU["dannye"], _CASH_GPU["gamma"], _CASH_GPU["beta"]


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization to each row of the input matrix.

    Parameters
    ----------
    input : list or numpy.ndarray of float
        Flattened matrix in row-major order. Its length must be divisible by row_size.
    gamma : list or numpy.ndarray of float
        Scale parameter, length = row_size.
    beta : list or numpy.ndarray of float
        Shift parameter, length = row_size.
    row_size : int
        Number of features per row (i.e., number of columns).
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    numpy.ndarray
        Flattened matrix of the same shape as input, containing the row-wise
        normalized results.
    """
    vhod_massiv = np.ascontiguousarray(input, dtype=np.float32)
    iskhodnaya_forma = vhod_massiv.shape
    ploskiy_vhod = vhod_massiv.ravel()

    if ploskiy_vhod.size == 0 or row_size <= 0:
        return np.empty(iskhodnaya_forma, dtype=np.float32)

    gamma_massiv = np.ascontiguousarray(gamma, dtype=np.float32).ravel()
    beta_massiv = np.ascontiguousarray(beta, dtype=np.float32).ravel()

    chislo_strok = ploskiy_vhod.size // row_size
    razmer_dannykh_bayt = ploskiy_vhod.nbytes
    razmer_parametrov_bayt = gamma_massiv.nbytes

    dannye_ustroystvo, gamma_ustroystvo, beta_ustroystvo = _poluchit_bufery(
        razmer_dannykh_bayt, razmer_parametrov_bayt)

    cuda.memcpy_htod_async(dannye_ustroystvo, ploskiy_vhod)
    cuda.memcpy_htod_async(gamma_ustroystvo, gamma_massiv)
    cuda.memcpy_htod_async(beta_ustroystvo, beta_massiv)

    razmer_bloka = _MAKS_RAZMER_BLOKA
    if row_size < _MAKS_RAZMER_BLOKA:
        razmer_bloka = 32
        while razmer_bloka < row_size:
            razmer_bloka <<= 1

    if row_size <= _MAKS_CHISEL_SHARED:
        shared_bayt = (row_size + 32) * 4
        _YADRO_S_CASH(
            dannye_ustroystvo,
            gamma_ustroystvo,
            beta_ustroystvo,
            np.int32(row_size),
            np.float32(eps),
            block=(razmer_bloka, 1, 1),
            grid=(chislo_strok, 1, 1),
            shared=shared_bayt,
        )
    else:
        _YADRO_BEZ_CASH(
            dannye_ustroystvo,
            gamma_ustroystvo,
            beta_ustroystvo,
            np.int32(row_size),
            np.float32(eps),
            block=(razmer_bloka, 1, 1),
            grid=(chislo_strok, 1, 1),
        )

    rezultat = np.empty_like(ploskiy_vhod)
    cuda.memcpy_dtoh(rezultat, dannye_ustroystvo)

    return rezultat.reshape(iskhodnaya_forma)
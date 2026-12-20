#include "gelu_cuda.h"

#include <cuda_runtime.h>
#include <cmath>
#include <vector>

__global__ void gelu_kernel(const float* vhod, float* vyhod, int razmer) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= razmer) return;

    const float sqrt2pi = 0.7978845608028654f;
    const float koeff = 0.044715f;

    const float x = vhod[i];
    const float x3 = x * x * x;
    const float argument = sqrt2pi * (x + koeff * x3);

    const float eksponenta = expf(2.0f * argument);
    const float tanh_znachenie = 1.0f - 2.0f / (eksponenta + 1.0f);

    vyhod[i] = 0.5f * x * (1.0f + tanh_znachenie);
}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const int razmer = static_cast<int>(input.size());
    std::vector<float> vyhod(razmer);

    if (razmer == 0) return vyhod;

    float* vhod_ustroystvo = nullptr;
    float* vyhod_ustroystvo = nullptr;
    cudaMalloc(&vhod_ustroystvo, razmer * sizeof(float));
    cudaMalloc(&vyhod_ustroystvo, razmer * sizeof(float));
    cudaMemcpy(vhod_ustroystvo, input.data(), razmer * sizeof(float),
               cudaMemcpyHostToDevice);

    const int potokov_na_blok = 256;
    const int blokov = (razmer + potokov_na_blok - 1) / potokov_na_blok;

    gelu_kernel<<<blokov, potokov_na_blok>>>(vhod_ustroystvo, vyhod_ustroystvo, razmer);

    cudaMemcpy(vyhod.data(), vyhod_ustroystvo, razmer * sizeof(float),
               cudaMemcpyDeviceToHost);

    cudaFree(vhod_ustroystvo);
    cudaFree(vyhod_ustroystvo);

    return vyhod;
}
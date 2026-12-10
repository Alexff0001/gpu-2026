#include "gelu_cuda.h"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = (call); \
        if (error != cudaSuccess) { \
            throw std::runtime_error(cudaGetErrorString(error)); \
        } \
    } while (0)

__global__ void gelu_kernel(
    const float* input,
    float* output,
    int size
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        float x = input[i];
        float z = 0.7978845608f * (x + 0.044715f * x * x * x);

        output[i] = 0.5f * x * (1.0f + tanhf(z));
    }
}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    int size = static_cast<int>(input.size());
    std::vector<float> output(size);

    if (size == 0) {
        return output;
    }

    size_t bytes = size * sizeof(float);

    float* d_input = nullptr;
    float* d_output = nullptr;

    CUDA_CHECK(cudaMalloc(&d_input, bytes));

    try {
        CUDA_CHECK(cudaMalloc(&d_output, bytes));

        CUDA_CHECK(cudaMemcpy(
            d_input,
            input.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        int threadsPerBlock = 256;
        int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;

        gelu_kernel<<<blocksPerGrid, threadsPerBlock>>>(
            d_input,
            d_output,
            size
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(
            output.data(),
            d_output,
            bytes,
            cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaFree(d_output));
        d_output = nullptr;

        CUDA_CHECK(cudaFree(d_input));
        d_input = nullptr;
    }
    catch (...) {
        if (d_output != nullptr) cudaFree(d_output);
        if (d_input != nullptr) cudaFree(d_input);
        throw;
    }

    return output;
}
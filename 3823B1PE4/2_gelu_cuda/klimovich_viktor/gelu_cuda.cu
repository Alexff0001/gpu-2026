#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <stdexcept>

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t error = (call);                                   \
        if (error != cudaSuccess) {                                   \
            throw std::runtime_error(cudaGetErrorString(error));      \
        }                                                             \
    } while (0)

#define KA (-2.0f * 0.7978845608028654f)
#define KB (KA * 0.044715f)

__global__ void GeluKernel(const float* input, float* output, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float x = input[i];
        output[i] = x / (1.0f + expf(x * (KA + KB * x * x)));
    }
}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const int size = static_cast<int>(input.size());
    std::vector<float> output(size);
    if (size == 0) {
        return output;
    }

    const size_t bytes = size * sizeof(float);
    float* d_input = nullptr;
    float* d_output = nullptr;

    try {
        CUDA_CHECK(cudaMalloc(&d_input, bytes));
        CUDA_CHECK(cudaMalloc(&d_output, bytes));
        CUDA_CHECK(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));

        const int block_size = 256;
        const int grid_size = (size + block_size - 1) / block_size;
        GeluKernel<<<grid_size, block_size>>>(d_input, d_output, size);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost));
    } catch (...) {
        cudaFree(d_input);
        cudaFree(d_output);
        throw;
    }

    cudaFree(d_input);
    cudaFree(d_output);
    return output;
}

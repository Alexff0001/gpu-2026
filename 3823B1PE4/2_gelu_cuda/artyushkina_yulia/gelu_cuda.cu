#include "gelu_cuda.h"
#include <cuda_runtime.h>
#include <cmath>

__global__ void gelu_kernel(const float* __restrict__ input, float* __restrict__ output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float x = input[idx];
        float x3 = x * x * x;
        
        float inner = 0.79788456f * (x + 0.044715f * x3);
        float e2 = expf(2.0f * inner);
        float tanh_val = (e2 - 1.0f) / (e2 + 1.0f);
        
        output[idx] = 0.5f * x * (1.0f + tanh_val);
    }
}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const int n = input.size();
    std::vector<float> output(n);
    
    if (n == 0) return output;

    float *d_input = nullptr;
    float *d_output = nullptr;
    size_t bytes = n * sizeof(float);

    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);

    cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice);

    int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;

    gelu_kernel<<<grid_size, block_size>>>(d_input, d_output, n);

    cudaDeviceSynchronize(); 
    cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);

    return output;
}
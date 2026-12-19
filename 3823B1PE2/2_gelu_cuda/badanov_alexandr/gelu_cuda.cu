#include "gelu_cuda.h"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {
inline void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
__global__ void GeluKernel(const float* input, float* output, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        constexpr float k = 0.7978845608028654f;
        constexpr float c = 0.044715f;
        const float x = input[i];
        output[i] = 0.5f * x * (1.0f + tanhf(k * (x + c * x * x * x)));
    }
}
}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) return {};
    const std::size_t bytes = input.size() * sizeof(float);
    std::vector<float> output(input.size());
    float *d_input = nullptr, *d_output = nullptr;
    try {
        CheckCuda(cudaMalloc(&d_input, bytes), "cudaMalloc(input)");
        CheckCuda(cudaMalloc(&d_output, bytes), "cudaMalloc(output)");
        CheckCuda(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice), "copy input");
        constexpr int threads = 256;
        const int blocks = static_cast<int>((input.size() + threads - 1) / threads);
        GeluKernel<<<blocks, threads>>>(d_input, d_output, input.size());
        CheckCuda(cudaGetLastError(), "GeluKernel launch");
        CheckCuda(cudaDeviceSynchronize(), "GeluKernel execution");
        CheckCuda(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost), "copy output");
    } catch (...) {
        if (d_input) cudaFree(d_input);
        if (d_output) cudaFree(d_output);
        throw;
    }
    if (d_input) CheckCuda(cudaFree(d_input), "cudaFree(input)");
    if (d_output) CheckCuda(cudaFree(d_output), "cudaFree(output)");
    return output;
}

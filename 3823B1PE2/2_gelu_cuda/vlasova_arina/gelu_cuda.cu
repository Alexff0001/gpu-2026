
#include "gelu_cuda.h"

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <limits>

__global__ void GeluKernel(const float* input, float* output, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        constexpr float coefficient = 0.79788456f;
        constexpr float cubic_coefficient = 0.044715f;

        float x = input[i];
        float x3 = x * x * x;

        float z = coefficient * (x + cubic_coefficient * x3);

        output[i] = x / (1.0f + expf(-2.0f * z));
    }
}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) {
        return {};
    }

    if (input.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("Input vector is too large");
    }

    int size = static_cast<int>(input.size());
    size_t bytes = size * sizeof(float);

    std::vector<float> output(size);

    float* d_input = nullptr;
    float* d_output = nullptr;

    cudaError_t err = cudaMalloc(&d_input, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMalloc(&d_output, bytes);
    if (err != cudaSuccess) {
        cudaFree(d_input);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_input);
        cudaFree(d_output);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    constexpr int threads = 256;
    int blocks = (size + threads - 1) / threads;

    GeluKernel<<<blocks, threads>>>(d_input, d_output, size);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_input);
        cudaFree(d_output);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);

    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    return output;
}


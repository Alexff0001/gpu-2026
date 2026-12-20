#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <stdexcept>

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t error = (call);                                   \
        if (error != cudaSuccess) {                                   \
            throw std::runtime_error(cudaGetErrorString(error));      \
        }                                                             \
    } while (0)

#define MAX_BLOCK_SIZE 256

__global__ void SoftmaxKernel(const float* input, float* output, int row_size) {
    extern __shared__ float shared[];

    const float* row_input = input + static_cast<size_t>(blockIdx.x) * row_size;
    float* row_output = output + static_cast<size_t>(blockIdx.x) * row_size;
    int tid = threadIdx.x;

    float max_value = -INFINITY;
    for (int i = tid; i < row_size; i += blockDim.x) {
        max_value = fmaxf(max_value, row_input[i]);
    }
    shared[tid] = max_value;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }
    max_value = shared[0];
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x) {
        sum += expf(row_input[i] - max_value);
    }
    shared[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    sum = shared[0];

    for (int i = tid; i < row_size; i += blockDim.x) {
        row_output[i] = expf(row_input[i] - max_value) / sum;
    }
}

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    std::vector<float> output(input.size());
    if (input.empty() || row_count <= 0) {
        return output;
    }

    const int row_size = static_cast<int>(input.size() / row_count);
    const size_t bytes = input.size() * sizeof(float);
    float* d_input = nullptr;
    float* d_output = nullptr;

    int block_size = 1;
    while (block_size * 2 <= row_size && block_size * 2 <= MAX_BLOCK_SIZE) {
        block_size *= 2;
    }

    try {
        CUDA_CHECK(cudaMalloc(&d_input, bytes));
        CUDA_CHECK(cudaMalloc(&d_output, bytes));
        CUDA_CHECK(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));

        SoftmaxKernel<<<row_count, block_size, block_size * sizeof(float)>>>(d_input, d_output, row_size);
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

#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <limits>
#include <cstddef>
#include <cmath>

__global__ void SoftmaxKernel(
    const float* input,
    float* output,
    int row_size
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float shared[];

    float* reduction = shared;

    float local_max = -INFINITY;

    for (int i = tid; i < row_size; i += blockDim.x) {
        float value = input[row * row_size + i];
        local_max = fmaxf(local_max, value);
    }

    reduction[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduction[tid] = fmaxf(
                reduction[tid],
                reduction[tid + stride]
            );
        }

        __syncthreads();
    }

    float row_max = reduction[0];

    float local_sum = 0.0f;

    for (int i = tid; i < row_size; i += blockDim.x) {
        float value = expf(
            input[row * row_size + i] - row_max
        );

        output[row * row_size + i] = value;
        local_sum += value;
    }

    reduction[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }

        __syncthreads();
    }

    float row_sum = reduction[0];

    for (int i = tid; i < row_size; i += blockDim.x) {
        output[row * row_size + i] /= row_sum;
    }
}

std::vector<float> SoftmaxCUDA(
    const std::vector<float>& input,
    int row_count
) {
    if (row_count <= 0) {
        throw std::invalid_argument("Row count must be positive");
    }

    if (input.empty() || input.size() % row_count != 0) {
        throw std::invalid_argument("Invalid input dimensions");
    }

    size_t row_size = input.size() / row_count;

    if (row_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("Row size is too large");
    }

    int columns = static_cast<int>(row_size);

    std::vector<float> output(input.size());

    float* d_input = nullptr;
    float* d_output = nullptr;

    size_t bytes = input.size() * sizeof(float);

    cudaError_t err = cudaMalloc(&d_input, bytes);

    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMalloc(&d_output, bytes);

    if (err != cudaSuccess) {
        cudaFree(d_input);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMemcpy(
        d_input,
        input.data(),
        bytes,
        cudaMemcpyHostToDevice
    );

    if (err != cudaSuccess) {
        cudaFree(d_input);
        cudaFree(d_output);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    constexpr int threads = 256;

    SoftmaxKernel<<<
        row_count,
        threads,
        threads * sizeof(float)
    >>>(d_input, d_output, columns);

    err = cudaGetLastError();

    if (err != cudaSuccess) {
        cudaFree(d_input);
        cudaFree(d_output);
        throw std::runtime_error(cudaGetErrorString(err));
    }

    err = cudaMemcpy(
        output.data(),
        d_output,
        bytes,
        cudaMemcpyDeviceToHost
    );

    cudaFree(d_input);
    cudaFree(d_output);

    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    return output;
}

#include "softmax_cuda.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstddef>
#include <stdexcept>
#include <cmath>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif

__global__ void SoftmaxKernel(
    float* data,
    int row_size
) {
    __shared__ float shared[BLOCK_SIZE];

    int tid = threadIdx.x;

    float* row = data +
        static_cast<std::size_t>(blockIdx.x) * row_size;

    // Step 1: Find local maximum
    float local_max = -CUDART_INF_F;

    for (int i = tid; i < row_size; i += BLOCK_SIZE) {
        local_max = fmaxf(local_max, row[i]);
    }

    shared[tid] = local_max;

    __syncthreads();

    // Reduce maximum
    for (int stride = BLOCK_SIZE / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {
            shared[tid] = fmaxf(
                shared[tid],
                shared[tid + stride]
            );
        }

        __syncthreads();
    }

    float row_max = shared[0];

    __syncthreads();

    // Step 2: Compute exponentials
    float local_sum = 0.0f;

    for (int i = tid; i < row_size; i += BLOCK_SIZE) {

        float value = expf(row[i] - row_max);

        row[i] = value;

        local_sum += value;
    }

    shared[tid] = local_sum;

    __syncthreads();

    // Step 3: Reduce sum
    for (int stride = BLOCK_SIZE / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    float row_sum = shared[0];

    // Step 4: Normalize
    for (int i = tid; i < row_size; i += BLOCK_SIZE) {
        row[i] /= row_sum;
    }
}


#ifndef ITEMS_PER_THREAD
#define ITEMS_PER_THREAD 32
#endif

__global__ void SoftmaxRegisterKernel(
    float* data,
    int row_size
) {
    __shared__ float shared[BLOCK_SIZE];

    int tid = threadIdx.x;

    float* row = data +
        static_cast<std::size_t>(blockIdx.x) * row_size;

    float values[ITEMS_PER_THREAD];

    float local_max = -CUDART_INF_F;

    // Load input values into registers
    #pragma unroll
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {

        int i = tid + j * BLOCK_SIZE;

        values[j] = (i < row_size)
            ? row[i]
            : -CUDART_INF_F;

        local_max = fmaxf(local_max, values[j]);
    }

    shared[tid] = local_max;

    __syncthreads();

    // Maximum reduction
    for (int stride = BLOCK_SIZE / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {
            shared[tid] = fmaxf(
                shared[tid],
                shared[tid + stride]
            );
        }

        __syncthreads();
    }

    float row_max = shared[0];

    __syncthreads();

    // Compute exponentials in registers
    float local_sum = 0.0f;

    #pragma unroll
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {

        values[j] = expf(values[j] - row_max);

        local_sum += values[j];
    }

    shared[tid] = local_sum;

    __syncthreads();

    // Sum reduction
    for (int stride = BLOCK_SIZE / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    float row_sum = shared[0];

    // Normalize and write result
    #pragma unroll
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {

        int i = tid + j * BLOCK_SIZE;

        if (i < row_size) {
            row[i] = values[j] / row_sum;
        }
    }
}

static void checkCuda(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            cudaGetErrorString(error)
        );
    }
}

std::vector<float> SoftmaxCUDA(
    const std::vector<float>& input,
    int row_count
) {
    if (input.empty() || row_count <= 0) {
        return {};
    }

    const int row_size =
        input.size() / row_count;

    const std::size_t bytes =
        input.size() * sizeof(float);

    float* d_data = nullptr;

    std::vector<float> result;

    try {
        checkCuda(cudaMalloc(&d_data, bytes));

        checkCuda(cudaMemcpy(
            d_data,
            input.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        
        if (row_size <= BLOCK_SIZE * ITEMS_PER_THREAD) {

            SoftmaxRegisterKernel<<<row_count, BLOCK_SIZE>>>(
                d_data, row_size
            );

        } else {

            SoftmaxKernel<<<row_count, BLOCK_SIZE>>>(
                d_data, row_size
            );
        }


        checkCuda(cudaGetLastError());

        result.resize(input.size());

        checkCuda(cudaMemcpy(
            result.data(),
            d_data,
            bytes,
            cudaMemcpyDeviceToHost
        ));
    }
    catch (...) {
        cudaFree(d_data);
        throw;
    }

    cudaFree(d_data);

    return result;
}

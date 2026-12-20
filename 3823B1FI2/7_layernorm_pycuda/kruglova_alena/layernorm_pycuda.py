import numpy as np

import pycuda.driver as cuda
import pycuda.autoinit

from pycuda.compiler import SourceModule
from functools import lru_cache


BLOCK_SIZE = 128
ITEMS_PER_THREAD = 32


CUDA_SOURCE = r"""

__global__ void LayerNormRegisterKernel(
    float* data,
    const float* gamma,
    const float* beta,
    int row_size,
    float eps
) {
    __shared__ float shared[BLOCK_SIZE];

    int tid = threadIdx.x;

    float* row = data +
        (size_t)blockIdx.x * row_size;

    float anchor = row[0];

    float values[ITEMS_PER_THREAD];

    float local_sum = 0.0f;

    // Load values into registers
    #pragma unroll
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {

        int i = tid + j * BLOCK_SIZE;

        values[j] = (i < row_size)
            ? row[i] - anchor
            : 0.0f;

        local_sum += values[j];
    }

    shared[tid] = local_sum;

    __syncthreads();

    // Mean reduction
    for (int stride = BLOCK_SIZE / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    float mean = shared[0] / row_size;

    __syncthreads();

    // Compute variance using cached values
    float local_variance = 0.0f;

    #pragma unroll
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {

        int i = tid + j * BLOCK_SIZE;

        values[j] = (i < row_size)
            ? values[j] - mean
            : 0.0f;

        local_variance += values[j] * values[j];
    }

    shared[tid] = local_variance;

    __syncthreads();

    // Variance reduction
    for (int stride = BLOCK_SIZE / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    float variance = shared[0] / row_size;

    float inv_std = rsqrtf(variance + eps);

    // Normalize, scale and shift
    #pragma unroll
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {

        int i = tid + j * BLOCK_SIZE;

        if (i < row_size) {

            float normalized = values[j] * inv_std;

            row[i] = normalized * gamma[i] + beta[i];
        }
    }
}

__global__ void LayerNormKernel(
    float* data,
    const float* gamma,
    const float* beta,
    int row_size,
    float eps
) {
    __shared__ float shared[BLOCK_SIZE];

    int tid = threadIdx.x;

    float* row = data +
        (size_t)blockIdx.x * row_size;

    // Shift values for numerical stability
    float anchor = row[0];

    // Step 1: Compute local sum
    float local_sum = 0.0f;

    for (int i = tid; i < row_size; i += BLOCK_SIZE) {
        local_sum += row[i] - anchor;
    }

    shared[tid] = local_sum;

    __syncthreads();

    // Reduce sum
    for (int stride = BLOCK_SIZE / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    float mean = shared[0] / row_size;

    __syncthreads();

    // Step 2: Compute local variance
    float local_variance = 0.0f;

    for (int i = tid; i < row_size; i += BLOCK_SIZE) {

        float diff = (row[i] - anchor) - mean;

        local_variance += diff * diff;
    }

    shared[tid] = local_variance;

    __syncthreads();

    // Reduce variance
    for (int stride = BLOCK_SIZE / 2;
         stride > 0; stride /= 2) {

        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }

        __syncthreads();
    }

    float variance = shared[0] / row_size;

    // Step 3: Compute inverse standard deviation
    float inv_std = rsqrtf(variance + eps);

    // Step 4: Normalize, scale and shift
    for (int i = tid; i < row_size; i += BLOCK_SIZE) {

        float normalized =
            ((row[i] - anchor) - mean) * inv_std;

        row[i] = normalized * gamma[i] + beta[i];
    }
}

"""


@lru_cache(maxsize=None)
def get_kernel(block_size, items, use_register):

    module = SourceModule(
        CUDA_SOURCE,
        options=[
            "-O3",
            f"-DBLOCK_SIZE={block_size}",
            f"-DITEMS_PER_THREAD={items}"
        ]
    )

    name = (
        "LayerNormRegisterKernel"
        if use_register
        else "LayerNormKernel"
    )

    return module, module.get_function(name)


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):

    data = np.ascontiguousarray(
        input, dtype=np.float32
    ).reshape(-1)

    gamma = np.ascontiguousarray(
        gamma, dtype=np.float32
    ).reshape(-1)

    beta = np.ascontiguousarray(
        beta, dtype=np.float32
    ).reshape(-1)

    if row_size <= 0:
        raise ValueError("Invalid row size")

    if data.size % row_size != 0:
        raise ValueError("Invalid input size")

    if gamma.size != row_size or beta.size != row_size:
        raise ValueError("Invalid gamma or beta size")

    if data.size == 0:
        return np.empty(0, dtype=np.float32)

    row_count = data.size // row_size

    module, kernel = get_kernel(
        BLOCK_SIZE,
        ITEMS_PER_THREAD,
        row_size <= BLOCK_SIZE * ITEMS_PER_THREAD
    )

    # Allocate GPU memory
    d_data = cuda.mem_alloc(data.nbytes)
    d_gamma = cuda.mem_alloc(gamma.nbytes)
    d_beta = cuda.mem_alloc(beta.nbytes)

    try:

        # Copy input to GPU
        cuda.memcpy_htod(d_data, data)
        cuda.memcpy_htod(d_gamma, gamma)
        cuda.memcpy_htod(d_beta, beta)

        # Launch CUDA kernel
        kernel(
            d_data,
            d_gamma,
            d_beta,
            np.int32(row_size),
            np.float32(eps),
            block=(BLOCK_SIZE, 1, 1),
            grid=(row_count, 1, 1)
        )

        # Allocate output on CPU
        result = np.empty_like(data)

        # Copy result back to CPU
        cuda.memcpy_dtoh(result, d_data)

    finally:

        d_data.free()
        d_gamma.free()
        d_beta.free()

    return result

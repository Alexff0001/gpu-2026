from functools import lru_cache
from operator import index

import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import context_dependent_memoize


_THREADS = 256

_KERNEL = r"""
__global__ void layernorm(float* values, const float* gamma, const float* beta,
                          unsigned long long width, float eps) {
    __shared__ float partial[256];

    const unsigned int lane = threadIdx.x;
    float* row = values + static_cast<unsigned long long>(blockIdx.x) * width;

    // Center at the first feature before summing to retain small variations.
    const float anchor = row[0];
    float sum = 0.0f;
    for (auto column = static_cast<unsigned long long>(lane); column < width; column += blockDim.x) {
        sum += row[column] - anchor;
    }
    partial[lane] = sum;
    __syncthreads();

    for (unsigned int step = blockDim.x / 2; step > 0; step /= 2) {
        if (lane < step) {
            partial[lane] += partial[lane + step];
        }
        __syncthreads();
    }
    const float mean_offset = partial[0] / static_cast<float>(width);
    __syncthreads();

    float squares = 0.0f;
    for (auto column = static_cast<unsigned long long>(lane); column < width; column += blockDim.x) {
        const float delta = (row[column] - anchor) - mean_offset;
        squares = fmaf(delta, delta, squares);
    }
    partial[lane] = squares;
    __syncthreads();

    for (unsigned int step = blockDim.x / 2; step > 0; step /= 2) {
        if (lane < step) {
            partial[lane] += partial[lane + step];
        }
        __syncthreads();
    }

    const float scale = rsqrtf(partial[0] / static_cast<float>(width) + eps);
    for (auto column = static_cast<unsigned long long>(lane); column < width; column += blockDim.x) {
        const float normalized = ((row[column] - anchor) - mean_offset) * scale;
        row[column] = fmaf(normalized, gamma[column], beta[column]);
    }
}
"""


@lru_cache(maxsize=1)
def _primary_context():
    return cuda.Device(0).retain_primary_context()


@context_dependent_memoize
def _layernorm_kernel():
    return SourceModule(_KERNEL).get_function("layernorm")


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Apply float32 layer normalization independently to each flattened row."""
    row_size = index(row_size)
    result = np.array(input, dtype=np.float32, order="C", copy=True).reshape(-1)
    gamma = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    beta = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)

    if row_size <= 0 or result.size % row_size:
        raise ValueError("input length must be divisible by a positive row_size")
    if gamma.size != row_size or beta.size != row_size:
        raise ValueError("gamma and beta must each contain row_size elements")
    if result.size == 0:
        return result

    cuda.init()
    context = None
    if cuda.Context.get_current() is None:
        context = _primary_context()
        context.push()
    try:
        _layernorm_kernel()(
            cuda.InOut(result), cuda.In(gamma), cuda.In(beta),
            np.uint64(row_size), np.float32(eps),
            block=(_THREADS, 1, 1), grid=(result.size // row_size, 1, 1),
        )
    finally:
        if context is not None:
            cuda.Context.pop()
    return result

from functools import lru_cache

import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import context_dependent_memoize


_KERNEL = r"""
__global__ void layernorm(float *data, const float *gamma, const float *beta,
                          int width, float eps) {
    extern __shared__ double partial[];
    const unsigned lane = threadIdx.x;
    float *row = data + (size_t)blockIdx.x * width;

    double sum = 0.0;
    for (int col = lane; col < width; col += blockDim.x)
        sum += row[col];
    partial[lane] = sum;
    __syncthreads();
    for (unsigned step = blockDim.x / 2; step > 0; step /= 2) {
        if (lane < step) partial[lane] += partial[lane + step];
        __syncthreads();
    }
    const double mean = partial[0] / width;
    // Every thread must read the mean before reusing partial for the variance.
    __syncthreads();

    double squared = 0.0;
    for (int col = lane; col < width; col += blockDim.x) {
        const double centered = row[col] - mean;
        squared += centered * centered;
    }
    partial[lane] = squared;
    __syncthreads();
    for (unsigned step = blockDim.x / 2; step > 0; step /= 2) {
        if (lane < step) partial[lane] += partial[lane + step];
        __syncthreads();
    }

    const double inv_std = rsqrt(partial[0] / width + eps);
    for (int col = lane; col < width; col += blockDim.x)
        row[col] = (row[col] - mean) * inv_std * gamma[col] + beta[col];
}
"""


@context_dependent_memoize
def _kernel():
    return SourceModule(_KERNEL).get_function("layernorm")


@lru_cache(maxsize=1)
def _default_context():
    return cuda.Device(0).retain_primary_context()


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Normalize each row of a flat float32 matrix, then scale and shift it."""
    result = np.array(input, dtype=np.float32, order="C", copy=True).reshape(-1)
    gamma = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    beta = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    if row_size <= 0 or result.size % row_size:
        raise ValueError("Input must consist of complete rows")
    if gamma.size != row_size or beta.size != row_size:
        raise ValueError("Expected one gamma and beta value per column")
    if not result.size:
        return result

    threads = min(256, 1 << (int(row_size) - 1).bit_length())
    rows = result.size // row_size
    cuda.init()
    context = None
    if cuda.Context.get_current() is None:
        context = _default_context()
        context.push()
    try:
        _kernel()(cuda.InOut(result), cuda.In(gamma), cuda.In(beta),
                  np.int32(row_size), np.float32(eps),
                  block=(threads, 1, 1), grid=(rows, 1), shared=threads * 8)
    finally:
        if context is not None:
            context.pop()
    return result

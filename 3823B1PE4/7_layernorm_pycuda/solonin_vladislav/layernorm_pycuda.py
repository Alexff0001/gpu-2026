import operator

import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import context_dependent_memoize


_THREADS = 256
_KERNEL = """
#define THREADS 256

__device__ float block_sum(float value, float* partial) {
    const unsigned int lane = threadIdx.x;
    partial[lane] = value;
    __syncthreads();
    for (unsigned int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    const float result = partial[0];
    __syncthreads();
    return result;
}

__global__ void normalize(float* values, const float* gamma, const float* beta,
                          int columns, float eps) {
    __shared__ float partial[THREADS];
    float* row = values + (size_t)blockIdx.x * columns;
    const unsigned int lane = threadIdx.x;

    // Center the mean reduction to preserve accuracy for rows with a large offset.
    const float origin = row[0];
    float sum = 0.0f;
    for (size_t i = lane; i < columns; i += THREADS) {
        sum += row[i] - origin;
    }
    const float mean_delta = block_sum(sum, partial) / columns;

    float squares = 0.0f;
    for (size_t i = lane; i < columns; i += THREADS) {
        const float delta = (row[i] - origin) - mean_delta;
        squares = fmaf(delta, delta, squares);
    }
    const float scale = rsqrtf(block_sum(squares, partial) / columns + eps);

    for (size_t i = lane; i < columns; i += THREADS) {
        const float delta = (row[i] - origin) - mean_delta;
        row[i] = fmaf(delta * scale, gamma[i], beta[i]);
    }
}
"""


@context_dependent_memoize
def _normalize_kernel():
    return SourceModule(_KERNEL).get_function("normalize")


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Apply float32 LayerNorm per row and return the flattened result."""
    row_size = operator.index(row_size)
    values = np.asarray(input, dtype=np.float32).ravel()
    gamma = np.asarray(gamma, dtype=np.float32).ravel()
    beta = np.asarray(beta, dtype=np.float32).ravel()
    if not 0 < row_size <= np.iinfo(np.int32).max or values.size % row_size:
        raise ValueError("Invalid row_size")
    if gamma.size != row_size or beta.size != row_size:
        raise ValueError("gamma and beta must have row_size elements")
    eps = np.float32(eps)
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not values.size:
        return values.copy()

    if cuda.Context.get_current() is None:
        import pycuda.autoprimaryctx  # Initialize a context for standalone use.

    data_gpu = cuda.mem_alloc(values.nbytes)
    gamma_gpu = cuda.mem_alloc(gamma.nbytes)
    beta_gpu = cuda.mem_alloc(beta.nbytes)
    cuda.memcpy_htod(data_gpu, values)
    cuda.memcpy_htod(gamma_gpu, gamma)
    cuda.memcpy_htod(beta_gpu, beta)
    _normalize_kernel()(
        data_gpu, gamma_gpu, beta_gpu, np.int32(row_size), eps,
        block=(_THREADS, 1, 1), grid=(values.size // row_size, 1, 1),
    )
    output = np.empty_like(values)
    cuda.memcpy_dtoh(output, data_gpu)
    return output

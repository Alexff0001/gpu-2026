
import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule


CUDA_KERNEL = r"""
#include <math.h>

extern "C" __global__ void layernorm_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    int row_size,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float shared[];

    float* values = shared;
    float* reduction = shared + blockDim.x;

    int index = row * row_size + tid;

    values[tid] = input[index];
    __syncthreads();

    reduction[tid] = values[tid];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }

    float mean = reduction[0] / row_size;
    __syncthreads();

    float diff = values[tid] - mean;
    reduction[tid] = diff * diff;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduction[tid] += reduction[tid + stride];
        }
        __syncthreads();
    }

    float variance = reduction[0] / row_size;
    float inv_std = rsqrtf(variance + eps);

    output[index] = (values[tid] - mean) * inv_std
                    * gamma[tid] + beta[tid];
}
"""


_MODULE = SourceModule(CUDA_KERNEL)
_KERNEL = _MODULE.get_function("layernorm_kernel")


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization to each row of the input matrix.

    Parameters
    ----------
    input : list or numpy.ndarray of float
        Flattened matrix in row‑major order. Its length must be divisible by row_size.
    gamma : list or numpy.ndarray of float
        Scale parameter, length = row_size.
    beta : list or numpy.ndarray of float
        Shift parameter, length = row_size.
    row_size : int
        Number of features per row (i.e., number of columns).
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    numpy.ndarray
        Flattened matrix of the same shape as input, containing the row‑wise
        normalized results.
    """

    input = np.asarray(input, dtype=np.float32).reshape(-1)
    gamma = np.asarray(gamma, dtype=np.float32).reshape(-1)
    beta = np.asarray(beta, dtype=np.float32).reshape(-1)

    if not isinstance(row_size, (int, np.integer)) or row_size <= 0:
        raise ValueError("row_size must be a positive integer")

    if row_size & (row_size - 1):
        raise ValueError("row_size must be a power of 2")

    if row_size > 1024:
        raise ValueError("row_size must not exceed 1024")

    if input.size == 0 or input.size % row_size != 0:
        raise ValueError("Invalid input dimensions")

    if gamma.size != row_size or beta.size != row_size:
        raise ValueError("gamma and beta must have length row_size")

    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")

    if not np.all(np.isfinite(input)):
        raise ValueError("input must contain finite values")

    if not np.all(np.isfinite(gamma)) or not np.all(np.isfinite(beta)):
        raise ValueError("gamma and beta must contain finite values")

    row_count = input.size // row_size

    input = np.ascontiguousarray(input)
    gamma = np.ascontiguousarray(gamma)
    beta = np.ascontiguousarray(beta)

    output = np.empty_like(input)

    input_gpu = cuda.mem_alloc(input.nbytes)
    gamma_gpu = cuda.mem_alloc(gamma.nbytes)
    beta_gpu = cuda.mem_alloc(beta.nbytes)
    output_gpu = cuda.mem_alloc(output.nbytes)

    cuda.memcpy_htod(input_gpu, input)
    cuda.memcpy_htod(gamma_gpu, gamma)
    cuda.memcpy_htod(beta_gpu, beta)

    _KERNEL(
        input_gpu,
        gamma_gpu,
        beta_gpu,
        output_gpu,
        np.int32(row_size),
        np.float32(eps),
        block=(row_size, 1, 1),
        grid=(row_count, 1, 1),
        shared=2 * row_size * np.dtype(np.float32).itemsize
    )

    cuda.memcpy_dtoh(output, output_gpu)

    return output

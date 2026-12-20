
import math

import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule


_BLOCK_SIZE = 256
_WARP_SIZE = 32
_WARPS_PER_BLOCK = _BLOCK_SIZE // _WARP_SIZE


_KERNEL_SOURCE = r"""
#define BLOCK_SIZE 256
#define WARP_SIZE 32
#define WARPS_PER_BLOCK 8


__device__ __forceinline__ float warp_sum(float value)
{
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }

    return value;
}


__device__ __forceinline__ float block_sum(
    float value,
    float* shared
)
{
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int warp = threadIdx.x / WARP_SIZE;

    value = warp_sum(value);

    if (lane == 0)
    {
        shared[warp] = value;
    }

    __syncthreads();

    if (warp == 0)
    {
        value = (lane < WARPS_PER_BLOCK)
            ? shared[lane]
            : 0.0f;

        value = warp_sum(value);

        if (lane == 0)
        {
            shared[0] = value;
        }
    }

    __syncthreads();

    return shared[0];
}


extern "C" __global__ void layernorm_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    int row_size,
    float eps
)
{
    __shared__ float shared_sum[WARPS_PER_BLOCK];

    const unsigned long long offset =
        (unsigned long long)blockIdx.x * row_size;

    const float* row_input = input + offset;
    float* row_output = output + offset;


    // 1. Вычисление среднего значения строки.

    float local_sum = 0.0f;

    for (
        int i = threadIdx.x;
        i < row_size;
        i += BLOCK_SIZE
    )
    {
        local_sum += row_input[i];
    }

    const float mean =
        block_sum(local_sum, shared_sum) / (float)row_size;


    // 2. Вычисление дисперсии строки.

    float local_variance = 0.0f;

    for (
        int i = threadIdx.x;
        i < row_size;
        i += BLOCK_SIZE
    )
    {
        const float diff = row_input[i] - mean;
        local_variance += diff * diff;
    }

    const float variance =
        block_sum(local_variance, shared_sum) / (float)row_size;


    // 3. Нормализация и применение gamma и beta.

    const float inv_std = rsqrtf(variance + eps);

    for (
        int i = threadIdx.x;
        i < row_size;
        i += BLOCK_SIZE
    )
    {
        const float normalized =
            (row_input[i] - mean) * inv_std;

        row_output[i] =
            normalized * gamma[i] + beta[i];
    }
}
"""


_MODULE = None
_KERNEL = None


def _get_kernel():
    global _MODULE, _KERNEL

    if _KERNEL is None:
        device = cuda.Context.get_device()
        major, minor = device.compute_capability()
        architecture = f"sm_{major}{minor}"

        _MODULE = SourceModule(
            _KERNEL_SOURCE,
            options=["-O3"],
            arch=architecture,
            no_extern_c=True
        )

        _KERNEL = _MODULE.get_function("layernorm_kernel")

    return _KERNEL


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization independently to each row.

    Parameters
    ----------
    input : list or numpy.ndarray
        Flattened input matrix in row-major order.

    gamma : list or numpy.ndarray
        Scale parameter of length row_size.

    beta : list or numpy.ndarray
        Shift parameter of length row_size.

    row_size : int
        Number of features in each row.
        Must be a positive power of two.

    eps : float
        Small constant for numerical stability.

    Returns
    -------
    numpy.ndarray
        Flattened float32 array with normalized values.
    """

    if (
        isinstance(row_size, (bool, np.bool_))
        or not isinstance(row_size, (int, np.integer))
    ):
        raise ValueError("row_size must be an integer")

    row_size = int(row_size)

    if row_size <= 0 or (row_size & (row_size - 1)) != 0:
        raise ValueError("row_size must be a positive power of two")

    try:
        eps = float(eps)
    except (TypeError, ValueError):
        raise ValueError("eps must be a finite positive number")

    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive number")

    x = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    g = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    b = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)

    if x.size % row_size != 0:
        raise ValueError("input length must be divisible by row_size")

    if g.size != row_size or b.size != row_size:
        raise ValueError("gamma and beta must each have row_size elements")

    if x.size == 0:
        return np.empty(0, dtype=np.float32)

    row_count = x.size // row_size

    output = np.empty_like(x)

    kernel = _get_kernel()

    kernel(
        cuda.In(x),
        cuda.In(g),
        cuda.In(b),
        cuda.Out(output),
        np.int32(row_size),
        np.float32(eps),
        block=(_BLOCK_SIZE, 1, 1),
        grid=(int(row_count), 1, 1)
    )

    return output

import math
import operator

import numpy as np
from numba import cuda, float32


_THREADS = 256


@cuda.jit
def _layernorm_rows(values, gamma, beta, row_size, eps):
    row = cuda.blockIdx.x
    thread = cuda.threadIdx.x
    start = row * row_size
    scratch = cuda.shared.array(_THREADS, float32)

    # Subtract a value from the row before reducing to preserve small
    # differences when the whole row has a large common offset.
    anchor = values[start]
    total = float32(0.0)
    for column in range(thread, row_size, _THREADS):
        total += values[start + column] - anchor
    scratch[thread] = total
    cuda.syncthreads()

    stride = _THREADS // 2
    while stride > 0:
        if thread < stride:
            scratch[thread] += scratch[thread + stride]
        cuda.syncthreads()
        stride //= 2

    mean_delta = scratch[0] / float32(row_size)
    cuda.syncthreads()
    squared_sum = float32(0.0)
    for column in range(thread, row_size, _THREADS):
        centered = (values[start + column] - anchor) - mean_delta
        squared_sum += centered * centered
    scratch[thread] = squared_sum
    cuda.syncthreads()

    stride = _THREADS // 2
    while stride > 0:
        if thread < stride:
            scratch[thread] += scratch[thread + stride]
        cuda.syncthreads()
        stride //= 2

    inverse_std = float32(1.0) / math.sqrt(scratch[0] / float32(row_size) + eps)
    for column in range(thread, row_size, _THREADS):
        centered = (values[start + column] - anchor) - mean_delta
        values[start + column] = centered * inverse_std * gamma[column] + beta[column]


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Normalize each row on the GPU and return a flat float32 NumPy array.

    Uses Numba CUDA, as permitted by the laboratory README. The variance is
    the population variance; gamma and beta contain one value per column.
    """
    row_size = operator.index(row_size)
    if row_size <= 0:
        raise ValueError("row_size must be positive")
    epsilon = np.float32(eps)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("eps must be finite and positive in float32")

    values = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    scale = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    shift = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    if values.size % row_size != 0:
        raise ValueError("input length must be divisible by row_size")
    if scale.size != row_size or shift.size != row_size:
        raise ValueError("gamma and beta must each contain row_size values")
    if values.size == 0:
        return np.empty(0, dtype=np.float32)

    device_values = cuda.to_device(values)
    device_scale = cuda.to_device(scale)
    device_shift = cuda.to_device(shift)
    _layernorm_rows[values.size // row_size, _THREADS](
        device_values, device_scale, device_shift, row_size, epsilon
    )
    return device_values.copy_to_host()

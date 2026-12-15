from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

_KERNEL_SOURCE = r"""
#include <math.h>

__device__ __forceinline__ float warp_reduce_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float block_reduce_sum(
    float value, float* warp_sums) {

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_count = (int)blockDim.x >> 5;

    value = warp_reduce_sum(value);
    if (lane == 0) {
        warp_sums[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = (lane < warp_count) ? warp_sums[lane] : 0.0f;
        value = warp_reduce_sum(value);
        if (lane == 0) {
            warp_sums[0] = value;
        }
    }
    __syncthreads();

    return warp_sums[0];
}

extern "C" __global__ void layernorm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int row_size,
    float eps) {

    __shared__ float warp_sums[8]; // 256 threads = at most 8 warps.

    const int tid = (int)threadIdx.x;
    const int row = (int)blockIdx.x;
    const int row_offset = row * row_size;

    float local_sum = 0.0f;
    for (int col = tid; col < row_size; col += (int)blockDim.x) {
        local_sum += input[row_offset + col];
    }

    const float sum = block_reduce_sum(local_sum, warp_sums);
    const float mean = sum / (float)row_size;

    float local_sq_sum = 0.0f;
    for (int col = tid; col < row_size; col += (int)blockDim.x) {
        const float diff = input[row_offset + col] - mean;
        local_sq_sum += diff * diff;
    }

    const float sq_sum = block_reduce_sum(local_sq_sum, warp_sums);
    const float variance = sq_sum / (float)row_size;
    const float inv_std = rsqrtf(variance + eps);

    for (int col = tid; col < row_size; col += (int)blockDim.x) {
        const float normalized = (input[row_offset + col] - mean) * inv_std;
        output[row_offset + col] = normalized * gamma[col] + beta[col];
    }
}
"""

_KERNEL = None
_CUDA = None
_KERNEL_LOCK = threading.Lock()


def _get_kernel():
    global _KERNEL, _CUDA

    if _KERNEL is None:
        with _KERNEL_LOCK:
            if _KERNEL is None:
                import pycuda.autoinit
                import pycuda.driver as cuda
                from pycuda.compiler import SourceModule

                module = SourceModule(_KERNEL_SOURCE, options=["-O3"])
                _KERNEL = module.get_function("layernorm_kernel")
                _CUDA = cuda

    return _CUDA, _KERNEL


def _choose_block_size(row_size: int) -> int:
    if row_size <= 32:
        return 32
    if row_size >= 256:
        return 256
    return min(256, 1 << (row_size - 1).bit_length())


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    if isinstance(row_size, bool) or not isinstance(row_size, (int, np.integer)):
        raise TypeError("row_size must be an integer")
    row_size = int(row_size)
    if row_size <= 0:
        raise ValueError("row_size must be positive")

    eps = float(eps)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be a finite positive number")

    x = np.ascontiguousarray(np.asarray(input, dtype=np.float32).reshape(-1))
    scale = np.ascontiguousarray(np.asarray(gamma, dtype=np.float32).reshape(-1))
    shift = np.ascontiguousarray(np.asarray(beta, dtype=np.float32).reshape(-1))

    if scale.size != row_size or shift.size != row_size:
        raise ValueError("gamma and beta must both have length row_size")
    if x.size % row_size != 0:
        raise ValueError("input length must be divisible by row_size")

    row_count = x.size // row_size
    if row_count == 0:
        return np.empty_like(x)

    cuda, kernel = _get_kernel()
    output = np.empty_like(x)

    d_input = cuda.mem_alloc(x.nbytes)
    d_gamma = cuda.mem_alloc(scale.nbytes)
    d_beta = cuda.mem_alloc(shift.nbytes)
    d_output = cuda.mem_alloc(output.nbytes)

    cuda.memcpy_htod(d_input, x)
    cuda.memcpy_htod(d_gamma, scale)
    cuda.memcpy_htod(d_beta, shift)

    threads = _choose_block_size(row_size)
    kernel(
        d_input,
        d_gamma,
        d_beta,
        d_output,
        np.int32(row_size),
        np.float32(eps),
        block=(threads, 1, 1),
        grid=(row_count, 1, 1),
    )
    cuda.memcpy_dtoh(output, d_output)

    return output

from contextlib import ExitStack
from math import isfinite
from operator import index
from threading import Lock

import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import context_dependent_memoize


_KERNEL_SOURCE = r"""
__device__ double BlockSum(double value, double* warp_sums) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    for (unsigned offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    if (lane == 0) {
        warp_sums[warp] = value;
    }
    __syncthreads();

    double total = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0;
    for (unsigned offset = 16; offset > 0; offset >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, offset);
    }
    return total;
}

extern "C" __global__ void LayerNorm(float* values, const float* gamma, const float* beta,
                                     unsigned long long width, double eps) {
    __shared__ double sums[8];
    __shared__ double square_sums[8];

    float* row = values + static_cast<unsigned long long>(blockIdx.x) * width;
    double sum = 0.0;
    for (unsigned long long i = threadIdx.x; i < width; i += blockDim.x) {
        sum += row[i];
    }
    const double inverse_width = 1.0 / static_cast<double>(width);
    const double mean = BlockSum(sum, sums) * inverse_width;

    double squared = 0.0;
    for (unsigned long long i = threadIdx.x; i < width; i += blockDim.x) {
        const double centered = static_cast<double>(row[i]) - mean;
        squared += centered * centered;
    }
    const double variance = BlockSum(squared, square_sums) * inverse_width;
    const double inverse_std = 1.0 / sqrt(variance + eps);

    for (unsigned long long i = threadIdx.x; i < width; i += blockDim.x) {
        const double normalized = (static_cast<double>(row[i]) - mean) * inverse_std;
        row[i] = static_cast<float>(normalized * gamma[i] + beta[i]);
    }
}
"""

_cuda_lock = Lock()
_primary_context = None


@context_dependent_memoize
def _module():
    return SourceModule(_KERNEL_SOURCE, no_extern_c=True)


def _get_primary_context():
    global _primary_context
    with _cuda_lock:
        if _primary_context is None:
            _primary_context = cuda.Device(0).retain_primary_context()
        return _primary_context


def _run(values, scale, shift, width, eps):
    with _cuda_lock:
        kernel = _module().get_function("LayerNorm")

    threads = min(256, 1 << max(5, (width - 1).bit_length()))
    rows = values.size // width
    result = np.empty_like(values)
    with ExitStack() as allocations:
        device_values = cuda.mem_alloc(values.nbytes)
        allocations.callback(device_values.free)
        device_scale = cuda.mem_alloc(scale.nbytes)
        allocations.callback(device_scale.free)
        device_shift = cuda.mem_alloc(shift.nbytes)
        allocations.callback(device_shift.free)
        cuda.memcpy_htod(device_values, values)
        cuda.memcpy_htod(device_scale, scale)
        cuda.memcpy_htod(device_shift, shift)
        kernel(device_values, device_scale, device_shift, np.uint64(width), np.float64(eps),
               block=(threads, 1, 1), grid=(rows, 1, 1))
        cuda.memcpy_dtoh(result, device_values)
    return result


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    width = index(row_size)
    epsilon = float(eps)
    if width <= 0:
        raise ValueError("row_size must be positive")
    if not isfinite(epsilon) or epsilon < 0:
        raise ValueError("eps must be finite and non-negative")

    values = np.ascontiguousarray(input, dtype=np.float32).ravel()
    scale = np.ascontiguousarray(gamma, dtype=np.float32).ravel()
    shift = np.ascontiguousarray(beta, dtype=np.float32).ravel()
    if values.size % width:
        raise ValueError("input length must be divisible by row_size")
    if scale.size != width or shift.size != width:
        raise ValueError("gamma and beta must each contain row_size elements")
    if values.size == 0:
        return np.empty(0, dtype=np.float32)

    cuda.init()
    if cuda.Context.get_current() is not None:
        return _run(values, scale, shift, width, epsilon)

    primary_context = _get_primary_context()
    primary_context.push()
    try:
        return _run(values, scale, shift, width, epsilon)
    finally:
        cuda.Context.pop()

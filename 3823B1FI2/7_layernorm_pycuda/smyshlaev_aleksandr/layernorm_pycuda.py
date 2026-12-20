import operator

import numpy as np
import pycuda.autoinit
import pycuda.gpuarray as gpuarray
from pycuda.compiler import SourceModule


_SOURCE = r"""
__global__ void layernorm_kernel(const float* input, const float* gamma,
                                const float* beta, float* output, int width, float eps) {
    __shared__ float scratch[256];
    const int tid = threadIdx.x;
    const size_t offset = (size_t)blockIdx.x * width;
    // Subtract a row reference before summation to preserve small differences
    // when the input has a large common offset.
    const float base = input[offset];
    float sum = 0.0f;
    for (int col = tid; col < width; col += blockDim.x) {
        sum += input[offset + col] - base;
    }
    scratch[tid] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        __syncthreads();
    }
    const float mean_shift = scratch[0] / width;
    __syncthreads();
    float squared_sum = 0.0f;
    for (int col = tid; col < width; col += blockDim.x) {
        const float centered = (input[offset + col] - base) - mean_shift;
        squared_sum += centered * centered;
    }
    scratch[tid] = squared_sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (tid < step) scratch[tid] += scratch[tid + step];
        __syncthreads();
    }
    const float inverse_std = rsqrtf(scratch[0] / width + eps);
    for (int col = tid; col < width; col += blockDim.x) {
        const float centered = (input[offset + col] - base) - mean_shift;
        output[offset + col] = centered * inverse_std * gamma[col] + beta[col];
    }
}
"""

_module = None


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Apply row-wise LayerNorm on the GPU and return a flat float32 array."""
    row_size = operator.index(row_size)
    if row_size <= 0 or row_size > np.iinfo(np.int32).max:
        raise ValueError("row_size must be a positive int32 integer")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    x = np.ascontiguousarray(input, dtype=np.float32).ravel()
    g = np.ascontiguousarray(gamma, dtype=np.float32).ravel()
    b = np.ascontiguousarray(beta, dtype=np.float32).ravel()
    if x.size % row_size or g.size != row_size or b.size != row_size:
        raise ValueError("Input, gamma and beta sizes do not match row_size")
    if x.size == 0:
        return np.empty(0, dtype=np.float32)

    global _module
    if _module is None:
        _module = SourceModule(_SOURCE)
    kernel = _module.get_function("layernorm_kernel")
    device_x = gpuarray.to_gpu(x)
    device_g = gpuarray.to_gpu(g)
    device_b = gpuarray.to_gpu(b)
    device_output = gpuarray.empty_like(device_x)
    kernel(device_x, device_g, device_b, device_output, np.int32(row_size), np.float32(eps),
           block=(256, 1, 1), grid=(x.size // row_size, 1, 1))
    return device_output.get()

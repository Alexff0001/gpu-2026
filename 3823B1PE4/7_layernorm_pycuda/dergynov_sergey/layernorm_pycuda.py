from functools import lru_cache
from operator import index

import numpy as np
import pycuda.autoprimaryctx
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import DeviceMemoryPool


CUDA_SOURCE = r"""
__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

__device__ float block_sum(float value, float* scratch) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    value = warp_sum(value);

    if (lane == 0)
        scratch[warp] = value;

    __syncthreads();

    if (warp == 0) {
        float total = lane < 8 ? scratch[lane] : 0.0f;
        total = warp_sum(total);

        if (lane == 0)
            scratch[0] = total;
    }

    __syncthreads();
    float result = scratch[0];
    __syncthreads();

    return result;
}

extern "C" __global__
void layernorm_kernel(
    float* data,
    const float* gamma,
    const float* beta,
    int row_size,
    float eps
) {
    __shared__ float scratch[8];

    int tid = threadIdx.x;
    size_t base = (size_t)blockIdx.x * row_size;

    float sum = 0.0f;

    for (int i = tid; i < row_size; i += blockDim.x)
        sum += data[base + i];

    float mean = block_sum(sum, scratch) / row_size;
    float variance_sum = 0.0f;

    for (int i = tid; i < row_size; i += blockDim.x) {
        float diff = data[base + i] - mean;
        variance_sum += diff * diff;
    }

    float variance = block_sum(variance_sum, scratch) / row_size;
    float inv_std = rsqrtf(variance + eps);

    for (int i = tid; i < row_size; i += blockDim.x) {
        float normalized = (data[base + i] - mean) * inv_std;
        data[base + i] = normalized * gamma[i] + beta[i];
    }
}
"""


@lru_cache(maxsize=1)
def _get_pool():
    return DeviceMemoryPool()


@lru_cache(maxsize=1)
def _get_kernel():
    module = SourceModule(
        CUDA_SOURCE, options=["-O3"], no_extern_c=True
    )
    return module, module.get_function("layernorm_kernel")


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    row_size = index(row_size)
    if row_size <= 0:
        raise ValueError("row_size must be positive")

    x = np.ascontiguousarray(
        np.asarray(input, dtype=np.float32).reshape(-1)
    )
    g = np.ascontiguousarray(
        np.asarray(gamma, dtype=np.float32).reshape(-1)
    )
    b = np.ascontiguousarray(
        np.asarray(beta, dtype=np.float32).reshape(-1)
    )

    if x.size % row_size or g.size != row_size or b.size != row_size:
        raise ValueError("Invalid input, gamma or beta size")

    if x.size == 0:
        return np.empty(0, dtype=np.float32)

    rows = x.size // row_size
    output = np.empty_like(x)
    kernel = _get_kernel()[1]

    allocations = []
    try:
        for array in (x, g, b):
            ptr = _get_pool().allocate(array.nbytes)
            allocations.append(ptr)
            cuda.memcpy_htod(ptr, array)

        kernel(
            allocations[0], allocations[1], allocations[2],
            np.int32(row_size), np.float32(eps),
            block=(256, 1, 1), grid=(rows, 1, 1)
        )

        cuda.memcpy_dtoh(output, allocations[0])
    finally:
        for ptr in allocations:
            ptr.free()

    return output
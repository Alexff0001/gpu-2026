import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import context_dependent_memoize


_KERNEL = r"""
__device__ float blockSum(float value, float* scratch) {
    const unsigned t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    const float total = scratch[0];
    __syncthreads();
    return total;
}

__global__ void layernorm(float* data, const float* gamma, const float* beta,
                          int width, float eps) {
    extern __shared__ float scratch[];
    float* row = data + (size_t)blockIdx.x * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum += row[i];
    const float mean = blockSum(sum, scratch) / width;

    // Center before squaring to avoid cancellation in the variance.
    float squares = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float delta = row[i] - mean;
        squares += delta * delta;
    }
    const float inv = rsqrtf(blockSum(squares, scratch) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        row[i] = (row[i] - mean) * inv * gamma[i] + beta[i];
}
"""


@context_dependent_memoize
def _get_kernel():
    return SourceModule(_KERNEL).get_function("layernorm")


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Normalize each row and apply the feature-wise scale and bias."""
    data = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    scale = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    bias = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    if row_size <= 0 or data.size % row_size:
        raise ValueError("Invalid row size")
    if scale.size != row_size or bias.size != row_size:
        raise ValueError("gamma and beta must match row_size")
    if not data.size:
        return np.empty_like(data)

    threads = 256
    result = np.empty_like(data)
    device_data = cuda.to_device(data)
    _get_kernel()(
        device_data, cuda.In(scale), cuda.In(bias),
        np.int32(row_size), np.float32(eps),
        block=(threads, 1, 1), grid=(int(data.size // row_size), 1),
        shared=threads * data.itemsize,
    )
    cuda.memcpy_dtoh(result, device_data)
    return result

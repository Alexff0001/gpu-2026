import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import DeviceMemoryPool, context_dependent_memoize

_KERNEL = r"""
__device__ double sum_block(double value, double *scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    for (int d = 16; d; d /= 2)
        value += __shfl_down_sync(0xffffffff, value, d);
    if (!lane) scratch[warp] = value;
    __syncthreads();
    if (!warp) {
        value = lane < 8 ? scratch[lane] : 0.0;
        for (int d = 4; d; d /= 2)
            value += __shfl_down_sync(0xffffffff, value, d);
        if (!lane) scratch[0] = value;
    }
    __syncthreads();
    value = scratch[0];
    __syncthreads();
    return value;
}

__global__ void layer_norm(float *data, const float *gamma, const float *beta,
                           int width, float eps) {
    __shared__ double scratch[8];
    float *row = data + (size_t)blockIdx.x * width;
    double total = 0;
    for (int j = threadIdx.x; j < width; j += blockDim.x) total += row[j];
    const double mean = sum_block(total, scratch) / width;
    double squares = 0;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const double d = row[j] - mean;
        squares = fma(d, d, squares);
    }
    const double inv = rsqrt(sum_block(squares, scratch) / width + eps);
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        row[j] = fmaf(float((row[j] - mean) * inv), gamma[j], beta[j]);
}
"""


@context_dependent_memoize
def _resources():
    kernel = SourceModule(_KERNEL).get_function("layer_norm")
    return kernel, DeviceMemoryPool()


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    values, scale, bias = (
        np.ascontiguousarray(v, dtype=np.float32).ravel() for v in (input, gamma, beta)
    )
    if row_size <= 0 or values.size % row_size or scale.size != row_size or bias.size != row_size:
        raise ValueError("Invalid layer normalization dimensions")
    if not values.size:
        return np.empty_like(values)
    cuda.init()
    if cuda.Context.get_current() is None:
        import pycuda.autoinit

    kernel, pool = _resources()
    data, weights, offsets = (pool.allocate(v.nbytes) for v in (values, scale, bias))
    for buffer, array in ((data, values), (weights, scale), (offsets, bias)):
        cuda.memcpy_htod(buffer, array)
    kernel(data, weights, offsets, np.int32(row_size), np.float32(eps),
           block=(256, 1, 1), grid=(values.size // row_size, 1))
    output = np.empty_like(values)
    cuda.memcpy_dtoh(output, data)
    return output

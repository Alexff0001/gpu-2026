import atexit
import operator

import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import DeviceMemoryPool, PageLockedMemoryPool, context_dependent_memoize


CHUNK_BYTES = 32 * 1024 * 1024
STREAM_NON_BLOCKING = 1


KERNEL = r"""
static __device__ float ReduceSum(float value, float* sums)
{
    const int tid = threadIdx.x;
    sums[tid] = value;
    __syncthreads();

    for (int step = blockDim.x / 2; step > 0; step /= 2)
    {
        if (tid < step)
        {
            sums[tid] += sums[tid + step];
        }
        __syncthreads();
    }

    const float sum = sums[0];
    __syncthreads();
    return sum;
}

__global__ void LayerNorm(float* data, const float* gamma, const float* beta,
                          int row_size, float eps)
{
    extern __shared__ float sums[];

    const int tid = threadIdx.x;
    float* row = data + static_cast<size_t>(blockIdx.x) * row_size;

    // Keep the mean relative to the first value to preserve small differences.
    const float offset = row[0];
    float local_sum = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x)
    {
        local_sum += row[i] - offset;
    }
    const float mean_delta = ReduceSum(local_sum, sums) / row_size;

    float local_var = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x)
    {
        const float diff = (row[i] - offset) - mean_delta;
        local_var += diff * diff;
    }
    const float var = ReduceSum(local_var, sums) / row_size;
    const float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < row_size; i += blockDim.x)
    {
        const float normalized = ((row[i] - offset) - mean_delta) * inv_std;
        row[i] = gamma[i] * normalized + beta[i];
    }
}
"""


@context_dependent_memoize
def _get_kernel():
    return SourceModule(KERNEL).get_function("LayerNorm")


@context_dependent_memoize
def _get_pools():
    outputs = PageLockedMemoryPool()
    # Release cached host allocations before pycuda.autoinit closes the context.
    atexit.register(outputs.stop_holding)
    return DeviceMemoryPool(), outputs


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Normalize each row of a flat matrix and return a float32 array."""
    row_size = operator.index(row_size)
    values = np.asarray(input, dtype=np.float32).ravel()
    gamma = np.asarray(gamma, dtype=np.float32).ravel()
    beta = np.asarray(beta, dtype=np.float32).ravel()

    if row_size <= 0 or values.size % row_size != 0:
        raise ValueError("Input size must be divisible by the row size")
    if gamma.size != row_size or beta.size != row_size:
        raise ValueError("Gamma and beta must have one value per column")

    if values.size == 0:
        return np.empty_like(values)

    kernel = _get_kernel()
    device, outputs = _get_pools()
    d_gamma = device.allocate(gamma.nbytes)
    d_beta = device.allocate(beta.nbytes)
    cuda.memcpy_htod(d_gamma, gamma)
    cuda.memcpy_htod(d_beta, beta)

    block_size = min(256, 1 << (row_size.bit_length() - 1))
    rows = max(1, CHUNK_BYTES // (row_size * values.itemsize))
    chunk = min(values.size, rows * row_size)

    def normalize(part, buf):
        cuda.memcpy_htod(buf, part)
        kernel(buf, d_gamma, d_beta, np.int32(row_size), np.float32(eps),
               block=(block_size, 1, 1), grid=(part.size // row_size, 1),
               shared=block_size * values.itemsize)

    if values.size == chunk:
        res = np.empty_like(values)
        buf = device.allocate(values.nbytes)
        normalize(values, buf)
        cuda.memcpy_dtoh(res, buf)
        return res

    # Double buffering overlaps the next upload with the previous result transfer.
    res = outputs.allocate(values.shape, values.dtype)
    outputs.free_held()
    buffers = [device.allocate(chunk * values.itemsize) for _ in range(2)]
    streams = [cuda.Stream(flags=STREAM_NON_BLOCKING) for _ in range(2)]
    ready = cuda.Event(flags=cuda.event_flags.DISABLE_TIMING)
    try:
        for i, start in enumerate(range(0, values.size, chunk)):
            buf = buffers[i % 2]
            stream = streams[i % 2]
            stream.synchronize()
            normalize(values[start:start + chunk], buf)
            ready.record()
            stream.wait_for_event(ready)
            cuda.memcpy_dtoh_async(res[start:start + chunk], buf, stream)
    finally:
        for stream in streams:
            stream.synchronize()

    return res

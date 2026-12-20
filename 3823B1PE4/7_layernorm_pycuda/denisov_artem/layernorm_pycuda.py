import numpy as np
import pycuda.autoinit  # noqa: F401  (creates CUDA context)
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

_KERNEL_SRC = r"""
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// Sum over the whole block; result is returned to every thread.
__device__ float block_sum(float v, float* shared) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();                       // shared may be reused
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    v = (threadIdx.x < warps) ? shared[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    return shared[0];
}

// One CUDA block normalizes one row.
extern "C" __global__ void layernorm_kernel(const float* __restrict__ x,
                                            const float* __restrict__ gamma,
                                            const float* __restrict__ beta,
                                            float* __restrict__ y,
                                            int row_size, float eps)
{
    __shared__ float shared[32];
    const size_t base = (size_t)blockIdx.x * row_size;
    const float* row = x + base;
    float* out = y + base;

    // mean
    float s = 0.0f;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) s += row[i];
    const float mean = block_sum(s, shared) / row_size;

    // variance (two-pass, numerically stable)
    float sq = 0.0f;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        const float d = row[i] - mean;
        sq += d * d;
    }
    const float var = block_sum(sq, shared) / row_size;
    const float inv_std = rsqrtf(var + eps);

    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        out[i] = (row[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}
"""

_module = None
_kernel = None


def _get_kernel():
    global _module, _kernel
    if _kernel is None:
        _module = SourceModule(_KERNEL_SRC, no_extern_c=True,
                               options=["-O3", "--use_fast_math"])
        _kernel = _module.get_function("layernorm_kernel")
    return _kernel


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization to each row of the input matrix.

    Parameters
    ----------
    input : list or numpy.ndarray of float
        Flattened matrix in row-major order. Its length must be divisible by row_size.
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
        Flattened matrix of the same shape as input, containing the row-wise
        normalized results.
    """
    x = np.ascontiguousarray(input, dtype=np.float32).ravel()
    g = np.ascontiguousarray(gamma, dtype=np.float32).ravel()
    b = np.ascontiguousarray(beta, dtype=np.float32).ravel()
    row_size = int(row_size)

    if x.size == 0:
        return np.empty(0, dtype=np.float32)
    if x.size % row_size != 0:
        raise ValueError("input length must be divisible by row_size")
    if g.size != row_size or b.size != row_size:
        raise ValueError("gamma and beta must have length row_size")

    row_count = x.size // row_size
    y = np.empty_like(x)

    # Must be a multiple of 32: __shfl_xor_sync needs full warps.
    threads = 256
    if row_size < threads:
        threads = max(32, row_size // 32 * 32)
    elif row_size >= 4096:
        threads = 1024
    elif row_size >= 1024:
        threads = 512

    kernel = _get_kernel()
    kernel(cuda.In(x), cuda.In(g), cuda.In(b), cuda.Out(y),
           np.int32(row_size), np.float32(eps),
           block=(threads, 1, 1), grid=(row_count, 1))
    return y

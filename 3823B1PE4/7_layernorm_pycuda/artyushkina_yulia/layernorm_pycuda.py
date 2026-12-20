import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

_KERNEL_SRC = r"""
#define WARP 32

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = WARP / 2; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & (WARP - 1);
    const int wid  = threadIdx.x >> 5;
    const int nwarps = blockDim.x / WARP;

    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();

    if (wid == 0) {
        v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();

    float r = smem[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void layernorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    int n,
    float eps)
{
    __shared__ float smem[WARP];

    const int tid = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * (size_t)n;

    float mu, inv_sigma;

    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        const float4* x4  = reinterpret_cast<const float4*>(x + base);
        float4*       y4  = reinterpret_cast<float4*>(y + base);
        const float4* g4  = reinterpret_cast<const float4*>(gamma);
        const float4* b4  = reinterpret_cast<const float4*>(beta);

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
        mu = block_sum((s0 + s1) + (s2 + s3), smem) / (float)n;

        float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float d0 = v.x - mu, d1 = v.y - mu;
            float d2 = v.z - mu, d3 = v.w - mu;
            q0 += d0 * d0; q1 += d1 * d1;
            q2 += d2 * d2; q3 += d3 * d3;
        }
        inv_sigma = rsqrtf(block_sum((q0 + q1) + (q2 + q3), smem) / (float)n + eps);

        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float4 g = g4[i];
            float4 b = b4[i];
            float4 o;
            o.x = (v.x - mu) * inv_sigma * g.x + b.x;
            o.y = (v.y - mu) * inv_sigma * g.y + b.y;
            o.z = (v.z - mu) * inv_sigma * g.z + b.z;
            o.w = (v.w - mu) * inv_sigma * g.w + b.w;
            y4[i] = o;
        }
    } else {
        const float* xr = x + base;
        float*       yr = y + base;

        float s = 0.f;
        for (int i = tid; i < n; i += blockDim.x) s += xr[i];
        mu = block_sum(s, smem) / (float)n;

        float q = 0.f;
        for (int i = tid; i < n; i += blockDim.x) {
            float d = xr[i] - mu;
            q += d * d;
        }
        inv_sigma = rsqrtf(block_sum(q, smem) / (float)n + eps);

        for (int i = tid; i < n; i += blockDim.x) {
            yr[i] = (xr[i] - mu) * inv_sigma * gamma[i] + beta[i];
        }
    }
}
"""

_BLOCK = 256
_mod = SourceModule(_KERNEL_SRC, options=["-O3"])
_kernel = _mod.get_function("layernorm_kernel")

_cache = {}


def _get_buf(tag, nbytes):
    slot = _cache.get(tag)
    if slot is None or slot[0] < nbytes:
        alloc = cuda.mem_alloc(max(nbytes, 1))
        _cache[tag] = (nbytes, alloc)
        return alloc
    return slot[1]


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

    n = int(row_size)
    if n <= 0:
        raise ValueError("row_size must be positive")
    if x.size % n != 0:
        raise ValueError("input size must be divisible by row_size")
    if g.size != n or b.size != n:
        raise ValueError("gamma and beta must have row_size elements")

    out = np.empty_like(x)
    if x.size == 0:
        return out

    rows = x.size // n

    d_x = _get_buf("x", x.nbytes)
    d_y = _get_buf("y", x.nbytes)
    d_g = _get_buf("g", g.nbytes)
    d_b = _get_buf("b", b.nbytes)

    cuda.memcpy_htod(d_x, x)
    cuda.memcpy_htod(d_g, g)
    cuda.memcpy_htod(d_b, b)

    _kernel(
        d_x, d_g, d_b, d_y,
        np.int32(n),
        np.float32(eps),
        block=(_BLOCK, 1, 1),
        grid=(rows, 1, 1),
    )

    cuda.memcpy_dtoh(out, d_y)
    return out
import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as drv
from pycuda.compiler import SourceModule

_KERNEL_SOURCE = r"""
#define FULL_MASK 0xffffffffu

__device__ __forceinline__ float warp_all_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(FULL_MASK, v, offset);
    return v;
}

__device__ __forceinline__ float block_all_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_all_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int warps = blockDim.x >> 5;
    v = (lane < warps) ? scratch[lane] : 0.0f;
    v = warp_all_sum(v);
    __syncthreads();
    return v;
}

__global__ void layernorm_warp(const float* __restrict__ x, const float* __restrict__ gamma,
                               const float* __restrict__ beta, float* __restrict__ y,
                               int rows, int n, float eps) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const float* src = x + (size_t)row * n;
    float* dst = y + (size_t)row * n;

    float vals[32];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        const int col = k * 32 + lane;
        if (col >= n) break;
        vals[k] = src[col];
        sum += vals[k];
    }
    const float mean = warp_all_sum(sum) / n;

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        const int col = k * 32 + lane;
        if (col >= n) break;
        const float d = vals[k] - mean;
        sq += d * d;
    }
    const float rstd = rsqrtf(warp_all_sum(sq) / n + eps);

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        const int col = k * 32 + lane;
        if (col >= n) break;
        dst[col] = (vals[k] - mean) * rstd * __ldg(gamma + col) + __ldg(beta + col);
    }
}

__global__ void layernorm_block(const float* __restrict__ x, const float* __restrict__ gamma,
                                const float* __restrict__ beta, float* __restrict__ y,
                                int n, float eps) {
    __shared__ float scratch[32];

    const float4* src = reinterpret_cast<const float4*>(x + (size_t)blockIdx.x * n);
    float4* dst = reinterpret_cast<float4*>(y + (size_t)blockIdx.x * n);
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    const float4* b4 = reinterpret_cast<const float4*>(beta);
    const int vec_n = n >> 2;

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        const float4 v = src[i];
        local_sum += (v.x + v.y) + (v.z + v.w);
    }
    const float mean = block_all_sum(local_sum, scratch) / n;

    float local_sq = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        const float4 v = src[i];
        const float dx = v.x - mean;
        const float dy = v.y - mean;
        const float dz = v.z - mean;
        const float dw = v.w - mean;
        local_sq += (dx * dx + dy * dy) + (dz * dz + dw * dw);
    }
    const float rstd = rsqrtf(block_all_sum(local_sq, scratch) / n + eps);

    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        const float4 v = src[i];
        const float4 g = __ldg(g4 + i);
        const float4 b = __ldg(b4 + i);
        float4 r;
        r.x = (v.x - mean) * rstd * g.x + b.x;
        r.y = (v.y - mean) * rstd * g.y + b.y;
        r.z = (v.z - mean) * rstd * g.z + b.z;
        r.w = (v.w - mean) * rstd * g.w + b.w;
        dst[i] = r;
    }
}

__global__ void layernorm_scalar(const float* __restrict__ x, const float* __restrict__ gamma,
                                 const float* __restrict__ beta, float* __restrict__ y,
                                 int n, float eps) {
    __shared__ float scratch[32];

    const float* src = x + (size_t)blockIdx.x * n;
    float* dst = y + (size_t)blockIdx.x * n;

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        local_sum += src[i];
    }
    const float mean = block_all_sum(local_sum, scratch) / n;

    float local_sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = src[i] - mean;
        local_sq += d * d;
    }
    const float rstd = rsqrtf(block_all_sum(local_sq, scratch) / n + eps);

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = (src[i] - mean) * rstd * __ldg(gamma + i) + __ldg(beta + i);
    }
}
"""

_WARP_MAX_COLS = 1024
_THREADS = 256
_ROWS_PER_BLOCK = _THREADS // 32


class _Runtime:
    def __init__(self):
        module = SourceModule(_KERNEL_SOURCE, options=["-O3", "--use_fast_math"])
        self.module = module
        self.warp_kernel = module.get_function("layernorm_warp")
        self.warp_kernel.prepare("PPPPiif")
        self.block_kernel = module.get_function("layernorm_block")
        self.block_kernel.prepare("PPPPif")
        self.scalar_kernel = module.get_function("layernorm_scalar")
        self.scalar_kernel.prepare("PPPPif")
        self.buffers = {}

    def buffer(self, name, nbytes):
        entry = self.buffers.get(name)
        if entry is None or entry[1] < nbytes:
            entry = (drv.mem_alloc(max(nbytes, 4)), nbytes)
            self.buffers[name] = entry
        return entry[0]


_runtime = None


def _get_runtime():
    global _runtime
    if _runtime is None:
        _runtime = _Runtime()
    return _runtime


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
    x = np.ascontiguousarray(input, dtype=np.float32)
    shape = x.shape
    x = x.reshape(-1)
    n = int(row_size)
    if x.size == 0 or n <= 0:
        return np.empty(shape, dtype=np.float32)

    g = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    b = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    rows = x.size // n

    rt = _get_runtime()
    d_x = rt.buffer("x", x.nbytes)
    d_y = rt.buffer("y", x.nbytes)
    d_g = rt.buffer("gamma", g.nbytes)
    d_b = rt.buffer("beta", b.nbytes)

    drv.memcpy_htod(d_x, x)
    drv.memcpy_htod(d_g, g)
    drv.memcpy_htod(d_b, b)

    if n <= _WARP_MAX_COLS:
        grid = ((rows + _ROWS_PER_BLOCK - 1) // _ROWS_PER_BLOCK, 1)
        rt.warp_kernel.prepared_call(grid, (_THREADS, 1, 1),
                                     d_x, d_g, d_b, d_y, rows, n, float(eps))
    elif (n & 3) == 0:
        rt.block_kernel.prepared_call((rows, 1), (_THREADS, 1, 1),
                                      d_x, d_g, d_b, d_y, n, float(eps))
    else:
        rt.scalar_kernel.prepared_call((rows, 1), (_THREADS, 1, 1),
                                       d_x, d_g, d_b, d_y, n, float(eps))

    out = np.empty(x.size, dtype=np.float32)
    drv.memcpy_dtoh(out, d_y)
    return out.reshape(shape)

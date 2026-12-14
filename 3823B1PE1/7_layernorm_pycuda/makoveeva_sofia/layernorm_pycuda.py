import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as drv
from pycuda.compiler import SourceModule

_KERNEL_SOURCE = r"""
#define FULL_MASK 0xffffffffu

__device__ __forceinline__ float warp_all_sum(float v) {
    for (int step = 16; step > 0; step >>= 1)
        v += __shfl_xor_sync(FULL_MASK, v, step);
    return v;
}

// Merge of two partial Welford states (count, mean, M2).
__device__ __forceinline__ void welford_merge(float& cnt, float& mean, float& m2,
                                              float cnt_b, float mean_b, float m2_b) {
    const float total = cnt + cnt_b;
    if (total == 0.0f) return;
    const float delta = mean_b - mean;
    const float w = cnt_b / total;
    mean += delta * w;
    m2 += m2_b + delta * delta * cnt * w;
    cnt = total;
}

__device__ __forceinline__ void warp_welford(float& cnt, float& mean, float& m2) {
    for (int step = 16; step > 0; step >>= 1) {
        const float c = __shfl_xor_sync(FULL_MASK, cnt, step);
        const float m = __shfl_xor_sync(FULL_MASK, mean, step);
        const float q = __shfl_xor_sync(FULL_MASK, m2, step);
        welford_merge(cnt, mean, m2, c, m, q);
    }
    // take lane 0 so that every lane has bit-identical statistics
    cnt = __shfl_sync(FULL_MASK, cnt, 0);
    mean = __shfl_sync(FULL_MASK, mean, 0);
    m2 = __shfl_sync(FULL_MASK, m2, 0);
}

// n <= 1024: one warp per row, the row is kept in registers (up to 32 per lane).
__global__ void layernorm_warp(const float* __restrict__ x, const float* __restrict__ gamma,
                               const float* __restrict__ beta, float* __restrict__ y,
                               int rows, int n, float eps) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const float* src = x + (size_t)row * n;
    float* dst = y + (size_t)row * n;

    float v[32];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        if (k * 32 >= n) break;
        const int c = k * 32 + lane;
        v[k] = (c < n) ? src[c] : 0.0f;
        sum += v[k];
    }
    const float mean = warp_all_sum(sum) / n;

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        if (k * 32 >= n) break;
        const int c = k * 32 + lane;
        const float d = (c < n) ? v[k] - mean : 0.0f;
        sq += d * d;
    }
    const float rstd = rsqrtf(warp_all_sum(sq) / n + eps);

    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        if (k * 32 >= n) break;
        const int c = k * 32 + lane;
        if (c < n) dst[c] = (v[k] - mean) * rstd * __ldg(gamma + c) + __ldg(beta + c);
    }
}

// n > 1024 (multiple of 4): one block per row, Welford statistics over float4 chunks.
__global__ void layernorm_block(const float* __restrict__ x, const float* __restrict__ gamma,
                                const float* __restrict__ beta, float* __restrict__ y,
                                int n, float eps) {
    __shared__ float s_cnt[32], s_mean[32], s_m2[32];

    const float4* src = reinterpret_cast<const float4*>(x + (size_t)blockIdx.x * n);
    float4* dst = reinterpret_cast<float4*>(y + (size_t)blockIdx.x * n);
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    const float4* b4 = reinterpret_cast<const float4*>(beta);
    const int vec_n = n >> 2;

    float cnt = 0.0f, mean = 0.0f, m2 = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        const float4 v = src[i];
        const float cm = 0.25f * ((v.x + v.y) + (v.z + v.w));
        const float dx = v.x - cm, dy = v.y - cm, dz = v.z - cm, dw = v.w - cm;
        welford_merge(cnt, mean, m2, 4.0f, cm, dx * dx + dy * dy + dz * dz + dw * dw);
    }

    warp_welford(cnt, mean, m2);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_cnt[warp] = cnt;
        s_mean[warp] = mean;
        s_m2[warp] = m2;
    }
    __syncthreads();

    const int warps = blockDim.x >> 5;
    cnt = (lane < warps) ? s_cnt[lane] : 0.0f;
    mean = (lane < warps) ? s_mean[lane] : 0.0f;
    m2 = (lane < warps) ? s_m2[lane] : 0.0f;
    warp_welford(cnt, mean, m2);

    const float rstd = rsqrtf(m2 / n + eps);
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
"""

_WARP_MAX_COLS = 1024
_THREADS = 256
_ROWS_PER_BLOCK = _THREADS // 32


class _Runtime:
    """Compiled kernels and device buffers, created on first use and reused."""

    def __init__(self):
        module = SourceModule(_KERNEL_SOURCE, options=["-O3", "--use_fast_math"])
        self.module = module
        self.warp_kernel = module.get_function("layernorm_warp")
        self.warp_kernel.prepare("PPPPiif")
        self.block_kernel = module.get_function("layernorm_block")
        self.block_kernel.prepare("PPPPif")
        self.buffers = {}

    def buffer(self, name, nbytes):
        current = self.buffers.get(name)
        if current is None or current[1] < nbytes:
            current = (drv.mem_alloc(max(nbytes, 4)), nbytes)
            self.buffers[name] = current
        return current[0]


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
    else:
        # row_size is a power of two, so n > 1024 is divisible by 4
        rt.block_kernel.prepared_call((rows, 1), (_THREADS, 1, 1),
                                      d_x, d_g, d_b, d_y, n, float(eps))

    # the launch is asynchronous: the host array is allocated while the kernel runs
    out = np.empty(x.size, dtype=np.float32)
    drv.memcpy_dtoh(out, d_y)
    return out.reshape(shape)

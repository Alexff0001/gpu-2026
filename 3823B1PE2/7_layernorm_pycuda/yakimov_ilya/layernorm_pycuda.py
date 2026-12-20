import atexit

import numpy as np
import pycuda.autoinit
import pycuda.driver as drv
from pycuda.compiler import SourceModule

_KERNEL_TEMPLATE = r"""
#define N        %(N)d
#define VEC      %(VEC)d
#define THREADS  %(THREADS)d
#define ITEMS    %(ITEMS)d

__device__ __forceinline__ float block_sum(float v, float* red)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = (lane < (THREADS >> 5)) ? red[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    return v;
}

__global__ void __launch_bounds__(THREADS)
ln_vec(float4* data, const float4* gamma, const float4* beta, float eps)
{
    __shared__ float red[32];
    float4* row = data + (size_t)blockIdx.x * VEC;
    float4 v[ITEMS];

    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int idx = threadIdx.x + i * THREADS;
        v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (idx < VEC) {
            v[i] = row[idx];
            s += (v[i].x + v[i].y) + (v[i].z + v[i].w);
        }
    }
    const float mean = block_sum(s, red) / (float)N;

    float q = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int idx = threadIdx.x + i * THREADS;
        if (idx < VEC) {
            const float a = v[i].x - mean, b = v[i].y - mean;
            const float c = v[i].z - mean, d = v[i].w - mean;
            q += (a * a + b * b) + (c * c + d * d);
        }
    }
    const float var = block_sum(q, red) / (float)N;
    const float inv_std = 1.0f / sqrtf(var + eps);

#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int idx = threadIdx.x + i * THREADS;
        if (idx < VEC) {
            const float4 g = gamma[idx];
            const float4 b = beta[idx];
            float4 r;
            r.x = fmaf(g.x, (v[i].x - mean) * inv_std, b.x);
            r.y = fmaf(g.y, (v[i].y - mean) * inv_std, b.y);
            r.z = fmaf(g.z, (v[i].z - mean) * inv_std, b.z);
            r.w = fmaf(g.w, (v[i].w - mean) * inv_std, b.w);
            row[idx] = r;
        }
    }
}

__global__ void __launch_bounds__(THREADS)
ln_generic(float* data, const float* gamma, const float* beta, float eps)
{
    __shared__ float red[32];
    float* row = data + (size_t)blockIdx.x * N;

    float s = 0.0f;
    for (int i = threadIdx.x; i < N; i += THREADS) s += row[i];
    const float mean = block_sum(s, red) / (float)N;

    float q = 0.0f;
    for (int i = threadIdx.x; i < N; i += THREADS) {
        const float d = row[i] - mean;
        q += d * d;
    }
    const float var = block_sum(q, red) / (float)N;
    const float inv_std = 1.0f / sqrtf(var + eps);

    for (int i = threadIdx.x; i < N; i += THREADS) {
        row[i] = fmaf(gamma[i], (row[i] - mean) * inv_std, beta[i]);
    }
}
"""

_MAX_ITEMS = 8
_CHUNK_ELEMS = 1 << 23

_kernels = {}
_state = {"stream": None, "data": None, "data_cap": 0, "gb": {}}


def _get_kernel(row_size):
    entry = _kernels.get(row_size)
    if entry is not None:
        return entry
    if row_size % 4 == 0:
        vec = row_size // 4
        threads = min(1024, max(32, (vec + 31) // 32 * 32))
        items = (vec + threads - 1) // threads
        is_vector = items <= _MAX_ITEMS
    else:
        vec, threads, items, is_vector = 0, 256, 1, False
    if not is_vector:
        vec, threads, items = max(vec, 1), 256, 1
    src = _KERNEL_TEMPLATE % {"N": row_size, "VEC": vec, "THREADS": threads, "ITEMS": items}
    mod = SourceModule(src, options=["-O3"])
    func = mod.get_function("ln_vec" if is_vector else "ln_generic")
    entry = (func, threads, is_vector)
    _kernels[row_size] = entry
    return entry


def _cleanup():
    _state["data"] = None
    _state["data_cap"] = 0
    _state["gb"].clear()
    _kernels.clear()


atexit.register(_cleanup)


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
    row_size = int(row_size)
    x = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    g = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    b = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    n = x.size
    if row_size <= 0 or n % row_size != 0:
        raise ValueError("input size must be divisible by row_size")
    if g.size != row_size or b.size != row_size:
        raise ValueError("gamma and beta must have length row_size")
    out = np.empty(n, dtype=np.float32)
    if n == 0:
        return out
    rows = n // row_size

    func, threads, _ = _get_kernel(row_size)

    st = _state
    if st["stream"] is None:
        st["stream"] = drv.Stream()
    stream = st["stream"]

    if st["data_cap"] < n:
        st["data"] = None
        st["data"] = drv.mem_alloc(n * 4)
        st["data_cap"] = n
    d_data = st["data"]

    gb = st["gb"].get(row_size)
    if gb is None:
        gb = (drv.mem_alloc(row_size * 4), drv.mem_alloc(row_size * 4))
        st["gb"] = {row_size: gb}
    d_gamma, d_beta = gb
    drv.memcpy_htod_async(d_gamma, g, stream)
    drv.memcpy_htod_async(d_beta, b, stream)

    base = int(d_data)
    rows_per_chunk = max(1, _CHUNK_ELEMS // row_size)
    eps32 = np.float32(eps)

    for r in range(0, rows, rows_per_chunk):
        cnt_rows = min(rows_per_chunk, rows - r)
        off = r * row_size
        cnt = cnt_rows * row_size
        drv.memcpy_htod_async(base + off * 4, x[off:off + cnt], stream)
        func(np.uintp(base + off * 4), np.uintp(int(d_gamma)), np.uintp(int(d_beta)), eps32,
             block=(threads, 1, 1), grid=(cnt_rows, 1), stream=stream)

    for r in range(0, rows, rows_per_chunk):
        cnt_rows = min(rows_per_chunk, rows - r)
        off = r * row_size
        cnt = cnt_rows * row_size
        drv.memcpy_dtoh_async(out[off:off + cnt], base + off * 4, stream)
    stream.synchronize()
    return out

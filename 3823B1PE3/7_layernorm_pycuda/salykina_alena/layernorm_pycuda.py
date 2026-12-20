from concurrent.futures import ThreadPoolExecutor

import numpy as np

import pycuda.autoinit  # noqa: F401  (создаёт CUDA-контекст)
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

# Один блок CUDA = одна строка. Если строка помещается в регистры
# (до MAX_THREADS * VEC float4), она читается из глобальной памяти один раз;
# иначе - запасной путь с повторным чтением строки.
_KERNEL_SOURCE = r"""
#define MAX_THREADS 512
#define VEC 8

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// сумма по блоку: shuffle внутри варпа, между варпами через shared memory
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    v = threadIdx.x < warps ? sh[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

// строка в регистрах, row_size % 4 == 0 и row_size <= MAX_THREADS * VEC * 4
__global__ void __launch_bounds__(MAX_THREADS) layernorm_cached(
        const float* __restrict__ x, const float* __restrict__ gamma,
        const float* __restrict__ beta, float* __restrict__ y,
        int row4, float eps) {
    __shared__ float sh[32];
    const float4* src = reinterpret_cast<const float4*>(x) + (size_t)blockIdx.x * row4;
    float4* dst = reinterpret_cast<float4*>(y) + (size_t)blockIdx.x * row4;
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    const float4* b4 = reinterpret_cast<const float4*>(beta);
    const float inv_n = 1.0f / (float)(row4 * 4);

    float4 v[VEC];
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < VEC; ++j) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < row4) {
            v[j] = __ldg(src + i);
            s += (v[j].x + v[j].y) + (v[j].z + v[j].w);
        }
    }
    const float mean = block_sum(s, sh) * inv_n;

    float q = 0.0f;
    #pragma unroll
    for (int j = 0; j < VEC; ++j) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < row4) {
            const float dx = v[j].x - mean, dy = v[j].y - mean;
            const float dz = v[j].z - mean, dw = v[j].w - mean;
            q += (dx * dx + dy * dy) + (dz * dz + dw * dw);
        }
    }
    const float rstd = rsqrtf(block_sum(q, sh) * inv_n + eps);

    #pragma unroll
    for (int j = 0; j < VEC; ++j) {
        const int i = threadIdx.x + j * blockDim.x;
        if (i < row4) {
            const float4 g = __ldg(g4 + i), b = __ldg(b4 + i);
            float4 r;
            r.x = g.x * ((v[j].x - mean) * rstd) + b.x;
            r.y = g.y * ((v[j].y - mean) * rstd) + b.y;
            r.z = g.z * ((v[j].z - mean) * rstd) + b.z;
            r.w = g.w * ((v[j].w - mean) * rstd) + b.w;
            dst[i] = r;
        }
    }
}

// любой row_size: три прохода по строке (среднее, дисперсия, запись)
__global__ void layernorm_generic(
        const float* __restrict__ x, const float* __restrict__ gamma,
        const float* __restrict__ beta, float* __restrict__ y,
        int row_size, float eps) {
    __shared__ float sh[32];
    const float* src = x + (size_t)blockIdx.x * row_size;
    float* dst = y + (size_t)blockIdx.x * row_size;
    const float inv_n = 1.0f / (float)row_size;

    float s = 0.0f;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) s += src[i];
    const float mean = block_sum(s, sh) * inv_n;

    float q = 0.0f;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        const float d = src[i] - mean;
        q += d * d;
    }
    const float rstd = rsqrtf(block_sum(q, sh) * inv_n + eps);

    for (int i = threadIdx.x; i < row_size; i += blockDim.x)
        dst[i] = gamma[i] * ((src[i] - mean) * rstd) + beta[i];
}
"""

_MAX_THREADS = 512
_VEC = 8
_CHUNK_ELEMS = 1 << 22  # ~16 МБ на кусок конвейера
_STREAMS = 3
_COPY_THREADS = 4

_module = None
_kernels = {}


def _get_kernel(name):
    global _module
    if _module is None:
        _module = SourceModule(_KERNEL_SOURCE, options=["-O3"])
    if name not in _kernels:
        kernel = _module.get_function(name)
        kernel.prepare("PPPPif")  # x, gamma, beta, y, int, float
        _kernels[name] = kernel
    return _kernels[name]


class _State:
    """Ресурсы живут между вызовами: выделяются при первом (прогревочном) вызове."""

    def __init__(self):
        self.cap = 0
        self.streams = []
        self.events = []
        self.d_gb = None
        self.pool = None

    def ensure(self, n, row_size, chunks):
        if not self.streams:
            self.streams = [cuda.Stream() for _ in range(_STREAMS)]
        if n > self.cap:
            # pinned-память на хосте: асинхронные копии идут DMA без промежуточного
            # буфера драйвера и могут перекрываться со счётом и друг с другом
            self.h_in = cuda.pagelocked_empty(n, np.float32)
            self.h_out = cuda.pagelocked_empty(n, np.float32)
            self.d_in = cuda.mem_alloc(n * 4)
            self.d_out = cuda.mem_alloc(n * 4)
            self.cap = n
        if self.d_gb is None or self.gb_cap < row_size:
            self.d_gb = cuda.mem_alloc(2 * row_size * 4)
            self.gb_cap = row_size
        while len(self.events) < chunks:
            self.events.append(cuda.Event(cuda.event_flags.DISABLE_TIMING))
        if self.pool is None:
            # np.copyto отпускает GIL, поэтому копии хост<->pinned идут параллельно
            # в нескольких потоках, пока основной поток ставит работу на GPU
            self.pool = ThreadPoolExecutor(max_workers=_COPY_THREADS)


_state = _State()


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
    x = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    g = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    b = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    row_size = int(row_size)
    y = np.empty_like(x)
    if x.size == 0 or row_size <= 0:
        return y
    if x.size % row_size != 0:
        raise ValueError("len(input) must be divisible by row_size")
    if g.size != row_size or b.size != row_size:
        raise ValueError("gamma and beta must have length row_size")
    rows = x.size // row_size
    n = x.size

    if row_size % 4 == 0 and row_size // 4 <= _MAX_THREADS * _VEC:
        kernel = _get_kernel("layernorm_cached")
        size_arg = row_size // 4
        threads = min(_MAX_THREADS, ((size_arg + _VEC - 1) // _VEC + 31) // 32 * 32)
    else:
        kernel = _get_kernel("layernorm_generic")
        size_arg = row_size
        threads = min(_MAX_THREADS, (row_size + 31) // 32 * 32)

    # конвейер по кускам из целых строк
    chunk_rows = max(1, min(rows, _CHUNK_ELEMS // row_size))
    chunks = (rows + chunk_rows - 1) // chunk_rows
    st = _state
    st.ensure(n, row_size, chunks)

    d_g = int(st.d_gb)
    d_b = d_g + row_size * 4
    cuda.memcpy_htod(d_g, g)
    cuda.memcpy_htod(d_b, b)
    d_in, d_out = int(st.d_in), int(st.d_out)

    def piece(i):
        r0 = i * chunk_rows
        r1 = min(rows, r0 + chunk_rows)
        return r0, r1, r0 * row_size, r1 * row_size

    # 1) потоки пула заранее копируют вход кусками в pinned-буфер;
    fills = []
    for i in range(chunks):
        _, _, lo, hi = piece(i)
        fills.append(st.pool.submit(np.copyto, st.h_in[lo:hi], x[lo:hi]))

    drains = []

    def drain(i):
        # кусок i посчитан и лежит в pinned-буфере -> поток пула копирует его в y
        _, _, lo, hi = piece(i)
        st.events[i].synchronize()
        drains.append(st.pool.submit(np.copyto, y[lo:hi], st.h_out[lo:hi]))

    # 2) основной поток по мере готовности входа ставит на GPU копию куска на
    #    устройство, ядро и копию назад; куски идут по нескольким stream'ам;
    for i in range(chunks):
        r0, r1, lo, hi = piece(i)
        s = st.streams[i % _STREAMS]
        fills[i].result()
        cuda.memcpy_htod_async(d_in + lo * 4, st.h_in[lo:hi], s)
        kernel.prepared_async_call(
            (r1 - r0, 1), (threads, 1, 1), s,
            d_in + lo * 4, d_g, d_b, d_out + lo * 4, np.int32(size_arg), np.float32(eps))
        cuda.memcpy_dtoh_async(st.h_out[lo:hi], d_out + lo * 4, s)
        st.events[i].record(s)
        # 3) и параллельно отдаёт пулу уже готовые куски на копирование в y
        if i >= _STREAMS:
            drain(i - _STREAMS)
    for i in range(max(0, chunks - _STREAMS), chunks):
        drain(i)
    for f in drains:
        f.result()
    return y

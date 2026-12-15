import threading

import numpy as np
import pycuda.autoinit  # noqa: F401  (creates the CUDA context)
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

_KERNEL_SRC = r"""
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = (threadIdx.x < warps) ? sh[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    const float res = sh[0];
    __syncthreads();
    return res;
}

// One block per row; VEC float4 values per thread are cached in registers,
// so the row is read from global memory once and written once.
template <int VEC>
__device__ __forceinline__ void layernorm_reg(const float* __restrict__ in,
                                              float* __restrict__ out,
                                              const float* __restrict__ gamma,
                                              const float* __restrict__ beta,
                                              int cols, float eps) {
    __shared__ float sh[32];
    const size_t base = (size_t)blockIdx.x * cols;
    const float4* x = reinterpret_cast<const float4*>(in + base);
    float4* y = reinterpret_cast<float4*>(out + base);
    const float4* g = reinterpret_cast<const float4*>(gamma);
    const float4* b = reinterpret_cast<const float4*>(beta);

    float4 v[VEC];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
        const int idx = threadIdx.x + k * blockDim.x;
        v[k] = __ldg(x + idx);
        sum += (v[k].x + v[k].y) + (v[k].z + v[k].w);
    }
    const float mean = block_sum(sum, sh) / (float)cols;

    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
        const float dx = v[k].x - mean;
        const float dy = v[k].y - mean;
        const float dz = v[k].z - mean;
        const float dw = v[k].w - mean;
        sq += (dx * dx + dy * dy) + (dz * dz + dw * dw);
    }
    const float inv_std = rsqrtf(block_sum(sq, sh) / (float)cols + eps);

#pragma unroll
    for (int k = 0; k < VEC; ++k) {
        const int idx = threadIdx.x + k * blockDim.x;
        const float4 gg = __ldg(g + idx);
        const float4 bb = __ldg(b + idx);
        y[idx] = make_float4((v[k].x - mean) * inv_std * gg.x + bb.x,
                             (v[k].y - mean) * inv_std * gg.y + bb.y,
                             (v[k].z - mean) * inv_std * gg.z + bb.z,
                             (v[k].w - mean) * inv_std * gg.w + bb.w);
    }
}

// Generic path for any row size (two passes over the row).
__device__ __forceinline__ void layernorm_simple(const float* __restrict__ in,
                                                 float* __restrict__ out,
                                                 const float* __restrict__ gamma,
                                                 const float* __restrict__ beta,
                                                 int cols, float eps) {
    __shared__ float sh[32];
    const float* x = in + (size_t)blockIdx.x * cols;
    float* y = out + (size_t)blockIdx.x * cols;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += x[i];
    const float mean = block_sum(sum, sh) / (float)cols;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float d = x[i] - mean;
        sq += d * d;
    }
    const float inv_std = rsqrtf(block_sum(sq, sh) / (float)cols + eps);

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        y[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

extern "C" {
__global__ void ln_reg1(const float* in, float* out, const float* g, const float* b,
                        int cols, float eps) {
    layernorm_reg<1>(in, out, g, b, cols, eps);
}
__global__ void ln_reg2(const float* in, float* out, const float* g, const float* b,
                        int cols, float eps) {
    layernorm_reg<2>(in, out, g, b, cols, eps);
}
__global__ void ln_reg4(const float* in, float* out, const float* g, const float* b,
                        int cols, float eps) {
    layernorm_reg<4>(in, out, g, b, cols, eps);
}
__global__ void ln_reg8(const float* in, float* out, const float* g, const float* b,
                        int cols, float eps) {
    layernorm_reg<8>(in, out, g, b, cols, eps);
}
__global__ void ln_simple(const float* in, float* out, const float* g, const float* b,
                          int cols, float eps) {
    layernorm_simple(in, out, g, b, cols, eps);
}
}
"""

_module = SourceModule(_KERNEL_SRC, no_extern_c=True, options=["-O3"])

_KERNELS = {
    1: _module.get_function("ln_reg1"),
    2: _module.get_function("ln_reg2"),
    4: _module.get_function("ln_reg4"),
    8: _module.get_function("ln_reg8"),
}
_SIMPLE = _module.get_function("ln_simple")
for _fn in list(_KERNELS.values()) + [_SIMPLE]:
    _fn.prepare("PPPPif")

_CTX = pycuda.autoinit.context

# Pinned staging buffers and streams for overlapped transfers.
_SLOTS = 4
_CHUNK_BYTES = 16 << 20  # 16 MB
_PIN_IN = [cuda.pagelocked_empty(_CHUNK_BYTES // 4, dtype=np.float32) for _ in range(_SLOTS)]
_PIN_OUT = [cuda.pagelocked_empty(_CHUNK_BYTES // 4, dtype=np.float32) for _ in range(_SLOTS)]
_STREAMS = [cuda.Stream() for _ in range(_SLOTS)]
_EVENTS = [cuda.Event() for _ in range(_SLOTS)]

_DEVICE_CACHE = {}


def _device_buffers(nbytes, cols):
    key = (nbytes, cols)
    state = _DEVICE_CACHE.get(key)
    if state is None:
        if len(_DEVICE_CACHE) >= 4:
            _DEVICE_CACHE.clear()
        state = (
            cuda.mem_alloc(nbytes),      # d_in
            cuda.mem_alloc(nbytes),      # d_out
            cuda.mem_alloc(cols * 4),    # d_gamma
            cuda.mem_alloc(cols * 4),    # d_beta
        )
        _DEVICE_CACHE[key] = state
    return state


def _pick_kernel(cols):
    """Pick a register-cached kernel and block size for this row length."""
    for vec in (8, 4, 2, 1):
        step = vec * 4
        if cols % step == 0:
            threads = cols // step
            if 64 <= threads <= 1024 and threads % 32 == 0:
                return _KERNELS[vec], threads
    threads = 32
    while threads * 2 <= 256 and threads * 2 < cols:
        threads *= 2
    return _SIMPLE, threads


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
    cols = int(row_size)
    n = x.size
    if cols <= 0 or n == 0:
        return np.empty(0, dtype=np.float32)
    if n % cols != 0:
        raise ValueError("input size must be divisible by row_size")
    if g.size != cols or b.size != cols:
        raise ValueError("gamma and beta must have length row_size")
    rows = n // cols

    d_in, d_out, d_g, d_b = _device_buffers(x.nbytes, cols)
    cuda.memcpy_htod(d_g, g)
    cuda.memcpy_htod(d_b, b)

    kern, threads = _pick_kernel(cols)
    cols32 = np.int32(cols)
    eps32 = np.float32(eps)
    out = np.empty(n, dtype=np.float32)

    row_bytes = cols * 4
    if row_bytes > _CHUNK_BYTES:
        # A single row is larger than a pinned slot: plain synchronous path.
        cuda.memcpy_htod(d_in, x)
        kern.prepared_call(
            (rows, 1, 1), (threads, 1, 1),
            int(d_in), int(d_out), int(d_g), int(d_b), cols32, eps32,
        )
        cuda.memcpy_dtoh(out, d_out)
        return out

    chunk_rows = max(1, min(rows, _CHUNK_BYTES // row_bytes))
    chunks = (rows + chunk_rows - 1) // chunk_rows

    issued = threading.Semaphore(0)
    free = threading.Semaphore(_SLOTS)
    ctx = _CTX

    def drain():
        ctx.push()
        try:
            for i in range(chunks):
                issued.acquire()
                slot = i % _SLOTS
                row0 = i * chunk_rows
                r = min(chunk_rows, rows - row0)
                off = row0 * cols
                sz = r * cols
                _EVENTS[slot].synchronize()
                np.copyto(out[off:off + sz], _PIN_OUT[slot][:sz])
                free.release()
        finally:
            ctx.pop()

    worker = threading.Thread(target=drain)
    worker.start()
    try:
        for i in range(chunks):
            slot = i % _SLOTS
            row0 = i * chunk_rows
            r = min(chunk_rows, rows - row0)
            off = row0 * cols
            sz = r * cols

            free.acquire()
            pin_in = _PIN_IN[slot][:sz]
            np.copyto(pin_in, x[off:off + sz])
            stream = _STREAMS[slot]
            cuda.memcpy_htod_async(int(d_in) + off * 4, pin_in, stream)
            kern.prepared_async_call(
                (r, 1, 1), (threads, 1, 1), stream,
                int(d_in) + off * 4, int(d_out) + off * 4,
                int(d_g), int(d_b), cols32, eps32,
            )
            cuda.memcpy_dtoh_async(_PIN_OUT[slot][:sz], int(d_out) + off * 4, stream)
            _EVENTS[slot].record(stream)
            issued.release()
    finally:
        worker.join()
    return out

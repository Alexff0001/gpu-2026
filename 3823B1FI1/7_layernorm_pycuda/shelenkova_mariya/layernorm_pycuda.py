import numpy as np
import pycuda.autoinit
import pycuda.driver as drv
from pycuda.compiler import SourceModule

_KERNEL_SOURCE = r"""
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = (lane < warps) ? red[lane] : 0.0f;
    return warp_sum(v);
}

extern "C" __global__ void layernorm_vec(float* data,
                                         const float* gamma,
                                         const float* beta,
                                         int row_size,
                                         float eps,
                                         int cached) {
    extern __shared__ float cache[];
    __shared__ float red_mean[32];
    __shared__ float red_var[32];

    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    const int n4 = row_size >> 2;

    float4* row4 = reinterpret_cast<float4*>(data + (size_t)blockIdx.x * row_size);
    float4* cache4 = reinterpret_cast<float4*>(cache);
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    const float4* b4 = reinterpret_cast<const float4*>(beta);

    float s = 0.0f;
    for (int i = tid; i < n4; i += threads) {
        const float4 v = row4[i];
        if (cached) cache4[i] = v;
        s += (v.x + v.y) + (v.z + v.w);
    }
    const float mean = block_sum(s, red_mean) / (float)row_size;

    float q = 0.0f;
    for (int i = tid; i < n4; i += threads) {
        const float4 v = cached ? cache4[i] : row4[i];
        const float dx = v.x - mean;
        const float dy = v.y - mean;
        const float dz = v.z - mean;
        const float dw = v.w - mean;
        q += (dx * dx + dy * dy) + (dz * dz + dw * dw);
    }
    const float var = block_sum(q, red_var) / (float)row_size;
    const float inv = rsqrtf(var + eps);

    for (int i = tid; i < n4; i += threads) {
        const float4 v = cached ? cache4[i] : row4[i];
        const float4 g = g4[i];
        const float4 b = b4[i];
        float4 o;
        o.x = (v.x - mean) * inv * g.x + b.x;
        o.y = (v.y - mean) * inv * g.y + b.y;
        o.z = (v.z - mean) * inv * g.z + b.z;
        o.w = (v.w - mean) * inv * g.w + b.w;
        row4[i] = o;
    }
}

extern "C" __global__ void layernorm_scalar(float* data,
                                            const float* gamma,
                                            const float* beta,
                                            int row_size,
                                            float eps) {
    __shared__ float red_mean[32];
    __shared__ float red_var[32];

    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    float* row = data + (size_t)blockIdx.x * row_size;

    float s = 0.0f;
    for (int i = tid; i < row_size; i += threads) {
        s += row[i];
    }
    const float mean = block_sum(s, red_mean) / (float)row_size;

    float q = 0.0f;
    for (int i = tid; i < row_size; i += threads) {
        const float d = row[i] - mean;
        q += d * d;
    }
    const float var = block_sum(q, red_var) / (float)row_size;
    const float inv = rsqrtf(var + eps);

    for (int i = tid; i < row_size; i += threads) {
        row[i] = (row[i] - mean) * inv * gamma[i] + beta[i];
    }
}
"""

_MODULE = SourceModule(_KERNEL_SOURCE)
_VEC_KERNEL = _MODULE.get_function("layernorm_vec")
_SCALAR_KERNEL = _MODULE.get_function("layernorm_scalar")

_NUM_STREAMS = 4
_STREAMS = [drv.Stream() for _ in range(_NUM_STREAMS)]
_PARAMS_READY = drv.Event()
_MAX_CACHED_ROW = 8192

_state = {"x": None, "x_bytes": 0, "gamma": None, "beta": None, "param_bytes": 0}


def _ensure_buffers(x_bytes, param_bytes):
    if x_bytes > _state["x_bytes"]:
        _state["x"] = None
        _state["x"] = drv.mem_alloc(x_bytes)
        _state["x_bytes"] = x_bytes
    if param_bytes > _state["param_bytes"]:
        _state["gamma"] = None
        _state["beta"] = None
        _state["gamma"] = drv.mem_alloc(param_bytes)
        _state["beta"] = drv.mem_alloc(param_bytes)
        _state["param_bytes"] = param_bytes


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    x = np.ascontiguousarray(np.asarray(input, dtype=np.float32).reshape(-1))
    g = np.ascontiguousarray(np.asarray(gamma, dtype=np.float32).reshape(-1))
    b = np.ascontiguousarray(np.asarray(beta, dtype=np.float32).reshape(-1))
    row_size = int(row_size)
    total = x.size

    if total == 0:
        return np.empty(0, dtype=np.float32)
    if row_size <= 0 or total % row_size != 0:
        raise ValueError("input length must be divisible by row_size")
    if g.size != row_size or b.size != row_size:
        raise ValueError("gamma and beta must have length row_size")

    rows = total // row_size
    _ensure_buffers(total * 4, row_size * 4)
    d_x = int(_state["x"])
    d_gamma = _state["gamma"]
    d_beta = _state["beta"]

    vec = (row_size % 4) == 0
    cached = vec and row_size <= _MAX_CACHED_ROW
    threads = 32
    if vec:
        threads = min(1024, max(32, row_size // 4))
        threads = (threads + 31) // 32 * 32
    shared_bytes = row_size * 4 if cached else 0

    num_chunks = _NUM_STREAMS if (total >= (1 << 20) and rows >= _NUM_STREAMS) else 1
    rows_per_chunk = (rows + num_chunks - 1) // num_chunks

    drv.memcpy_htod_async(d_gamma, g, _STREAMS[0])
    drv.memcpy_htod_async(d_beta, b, _STREAMS[0])
    _PARAMS_READY.record(_STREAMS[0])

    eps32 = np.float32(eps)
    row_size32 = np.int32(row_size)
    cached32 = np.int32(1 if cached else 0)

    chunks = []
    for ch in range(num_chunks):
        first_row = ch * rows_per_chunk
        chunk_rows = min(rows_per_chunk, rows - first_row)
        if chunk_rows <= 0:
            continue
        stream = _STREAMS[ch]
        start = first_row * row_size
        count = chunk_rows * row_size
        ptr = d_x + start * 4
        chunks.append((stream, start, count, ptr))

        drv.memcpy_htod_async(ptr, x[start:start + count], stream)
        if ch != 0:
            stream.wait_for_event(_PARAMS_READY)

        if vec:
            _VEC_KERNEL(np.uintp(ptr), d_gamma, d_beta, row_size32, eps32, cached32,
                        block=(threads, 1, 1), grid=(chunk_rows, 1),
                        shared=shared_bytes, stream=stream)
        else:
            _SCALAR_KERNEL(np.uintp(ptr), d_gamma, d_beta, row_size32, eps32,
                           block=(threads, 1, 1), grid=(chunk_rows, 1), stream=stream)

    out = np.empty(total, dtype=np.float32)

    for stream, start, count, ptr in chunks:
        drv.memcpy_dtoh_async(out[start:start + count], ptr, stream)
    for stream, start, count, ptr in chunks:
        stream.synchronize()

    return out

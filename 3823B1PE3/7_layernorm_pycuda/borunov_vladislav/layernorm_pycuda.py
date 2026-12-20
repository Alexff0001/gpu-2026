import numpy as np

KERNEL = r"""
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* buf) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) buf[wid] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    float w = (lane < nw) ? buf[lane] : 0.0f;
    if (wid == 0) w = warp_sum(w);
    if (threadIdx.x == 0) buf[0] = w;
    __syncthreads();
    return buf[0];
}

extern "C" __global__
void layernorm_16k(float* __restrict__ data,
                   const float* __restrict__ gamma,
                   const float* __restrict__ beta,
                   float eps) {
    __shared__ float buf0[32];
    __shared__ float buf1[32];
    const int tid = threadIdx.x;
    float4* d4 = reinterpret_cast<float4*>(data + static_cast<size_t>(blockIdx.x) * 16384);
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    const float4* b4 = reinterpret_cast<const float4*>(beta);

    float4 v[8];
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 x = d4[tid + k * 512];
        v[k] = x;
        s += x.x + x.y + x.z + x.w;
    }
    const float mean = block_sum(s, buf0) * (1.0f / 16384.0f);

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 x = v[k];
        const float d0 = x.x - mean;
        const float d1 = x.y - mean;
        const float d2 = x.z - mean;
        const float d3 = x.w - mean;
        sq += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
    const float inv_std = rsqrtf(block_sum(sq, buf1) * (1.0f / 16384.0f) + eps);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 512;
        const float4 x = v[k];
        const float4 g = g4[idx];
        const float4 bt = b4[idx];
        float4 y;
        y.x = g.x * (x.x - mean) * inv_std + bt.x;
        y.y = g.y * (x.y - mean) * inv_std + bt.y;
        y.z = g.z * (x.z - mean) * inv_std + bt.z;
        y.w = g.w * (x.w - mean) * inv_std + bt.w;
        d4[idx] = y;
    }
}

extern "C" __global__
void layernorm_vec4(float* __restrict__ data,
                    const float* __restrict__ gamma,
                    const float* __restrict__ beta,
                    int row_size,
                    float eps) {
    __shared__ float buf0[32];
    __shared__ float buf1[32];
    const int tid = threadIdx.x;
    const int n4 = row_size >> 2;
    float* row = data + static_cast<size_t>(blockIdx.x) * row_size;
    float4* d4 = reinterpret_cast<float4*>(row);
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    const float4* b4 = reinterpret_cast<const float4*>(beta);

    const float ref = row[0];
    float s = 0.0f;
    float sq = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = d4[i];
        const float dx = v.x - ref;
        const float dy = v.y - ref;
        const float dz = v.z - ref;
        const float dw = v.w - ref;
        s += dx + dy + dz + dw;
        sq += dx * dx + dy * dy + dz * dz + dw * dw;
    }

    const float total_s = block_sum(s, buf0);
    const float total_sq = block_sum(sq, buf1);
    const float inv_n = 1.0f / static_cast<float>(row_size);
    const float mean_diff = total_s * inv_n;
    const float var = fmaxf(total_sq * inv_n - mean_diff * mean_diff, 0.0f);
    const float mean = ref + mean_diff;
    const float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = d4[i];
        const float4 g = g4[i];
        const float4 bt = b4[i];
        float4 y;
        y.x = g.x * (v.x - mean) * inv_std + bt.x;
        y.y = g.y * (v.y - mean) * inv_std + bt.y;
        y.z = g.z * (v.z - mean) * inv_std + bt.z;
        y.w = g.w * (v.w - mean) * inv_std + bt.w;
        d4[i] = y;
    }
}

extern "C" __global__
void layernorm_scalar(float* __restrict__ data,
                      const float* __restrict__ gamma,
                      const float* __restrict__ beta,
                      int row_size,
                      float eps) {
    __shared__ float buf0[32];
    __shared__ float buf1[32];
    const int tid = threadIdx.x;
    float* row = data + static_cast<size_t>(blockIdx.x) * row_size;

    const float ref = row[0];
    float s = 0.0f;
    float sq = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x) {
        const float d = row[i] - ref;
        s += d;
        sq += d * d;
    }

    const float total_s = block_sum(s, buf0);
    const float total_sq = block_sum(sq, buf1);
    const float inv_n = 1.0f / static_cast<float>(row_size);
    const float mean_diff = total_s * inv_n;
    const float var = fmaxf(total_sq * inv_n - mean_diff * mean_diff, 0.0f);
    const float mean = ref + mean_diff;
    const float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < row_size; i += blockDim.x) {
        row[i] = gamma[i] * (row[i] - mean) * inv_std + beta[i];
    }
}
"""

_NUM_STREAMS = 4
_CHUNK_ELEMS = 4 * 1024 * 1024

_fn_16k = None
_fn_vec4 = None
_fn_scalar = None

_d_gamma = None
_d_beta = None
_param_cap = 0

_d_fallback = None
_fallback_cap = 0

_streams = None
_h_in = None
_h_out = None
_d_buf = None


def _ensure_init():
    global _fn_16k, _fn_vec4, _fn_scalar
    if _fn_16k is None:
        import pycuda.autoinit  # noqa: F401
        from pycuda.compiler import SourceModule
        mod = SourceModule(KERNEL, options=["-O3"])
        _fn_16k = mod.get_function("layernorm_16k")
        _fn_vec4 = mod.get_function("layernorm_vec4")
        _fn_scalar = mod.get_function("layernorm_scalar")


def _ensure_params(row_size):
    global _d_gamma, _d_beta, _param_cap
    if row_size <= _param_cap:
        return
    import pycuda.driver as cuda
    if _d_gamma is not None:
        _d_gamma.free()
        _d_beta.free()
    nbytes = row_size * 4
    _d_gamma = cuda.mem_alloc(nbytes)
    _d_beta = cuda.mem_alloc(nbytes)
    _param_cap = row_size


def _ensure_fallback(total):
    global _d_fallback, _fallback_cap
    if total <= _fallback_cap:
        return _d_fallback
    import pycuda.driver as cuda
    if _d_fallback is not None:
        _d_fallback.free()
    _d_fallback = cuda.mem_alloc(total * 4)
    _fallback_cap = total
    return _d_fallback


def _ensure_pipeline():
    global _streams, _h_in, _h_out, _d_buf
    if _streams is not None:
        return
    import pycuda.driver as cuda
    _streams = [cuda.Stream() for _ in range(_NUM_STREAMS)]
    _h_in = [cuda.pagelocked_empty(_CHUNK_ELEMS, dtype=np.float32) for _ in range(_NUM_STREAMS)]
    _h_out = [cuda.pagelocked_empty(_CHUNK_ELEMS, dtype=np.float32) for _ in range(_NUM_STREAMS)]
    _d_buf = [cuda.mem_alloc(_CHUNK_ELEMS * 4) for _ in range(_NUM_STREAMS)]


def _launch(d_data, row_count, row_size, eps, stream):
    if row_size == 16384:
        _fn_16k(
            d_data, _d_gamma, _d_beta, np.float32(eps),
            block=(512, 1, 1), grid=(row_count, 1), stream=stream,
        )
    elif row_size >= 4 and (row_size & 3) == 0:
        n4 = row_size >> 2
        if n4 >= 256:
            threads = 256
        elif n4 >= 128:
            threads = 128
        elif n4 >= 64:
            threads = 64
        else:
            threads = 32
        _fn_vec4(
            d_data, _d_gamma, _d_beta, np.int32(row_size), np.float32(eps),
            block=(threads, 1, 1), grid=(row_count, 1), stream=stream,
        )
    else:
        threads = 256 if row_size >= 256 else 32
        _fn_scalar(
            d_data, _d_gamma, _d_beta, np.int32(row_size), np.float32(eps),
            block=(threads, 1, 1), grid=(row_count, 1), stream=stream,
        )


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):

    import pycuda.driver as cuda

    arr = np.asarray(input, dtype=np.float32)
    shape = arr.shape
    row_size = int(row_size)

    if row_size <= 0 or arr.size == 0:
        return np.empty(shape, dtype=np.float32)

    flat = arr.ravel() if arr.flags.c_contiguous else np.ascontiguousarray(arr).ravel()
    g = np.asarray(gamma, dtype=np.float32)
    if not g.flags.c_contiguous or g.ndim != 1:
        g = np.ascontiguousarray(g).ravel()
    b = np.asarray(beta, dtype=np.float32)
    if not b.flags.c_contiguous or b.ndim != 1:
        b = np.ascontiguousarray(b).ravel()

    total = flat.size
    row_count = total // row_size

    _ensure_init()
    _ensure_params(row_size)
    cuda.memcpy_htod(_d_gamma, g)
    cuda.memcpy_htod(_d_beta, b)

    if total <= _CHUNK_ELEMS or row_count < _NUM_STREAMS or row_size > _CHUNK_ELEMS:
        d_data = _ensure_fallback(total)
        cuda.memcpy_htod(d_data, flat)
        _launch(d_data, row_count, row_size, eps, None)
        out = np.empty(total, dtype=np.float32)
        cuda.memcpy_dtoh(out, d_data)
        return out if len(shape) == 1 else out.reshape(shape)

    _ensure_pipeline()
    out = np.empty(total, dtype=np.float32)
    rows_per_chunk = _CHUNK_ELEMS // row_size
    pending = [None] * _NUM_STREAMS
    row_offset = 0
    chunk_idx = 0

    while row_offset < row_count:
        cur_rows = min(rows_per_chunk, row_count - row_offset)
        cur_elems = cur_rows * row_size
        elem_off = row_offset * row_size
        slot = chunk_idx % _NUM_STREAMS
        st = _streams[slot]

        if pending[slot] is not None:
            prev_off, prev_elems = pending[slot]
            st.synchronize()
            np.copyto(out[prev_off:prev_off + prev_elems], _h_out[slot][:prev_elems], casting="no")

        np.copyto(_h_in[slot][:cur_elems], flat[elem_off:elem_off + cur_elems], casting="no")
        cuda.memcpy_htod_async(_d_buf[slot], _h_in[slot][:cur_elems], stream=st)
        _launch(_d_buf[slot], cur_rows, row_size, eps, st)
        cuda.memcpy_dtoh_async(_h_out[slot][:cur_elems], _d_buf[slot], stream=st)
        pending[slot] = (elem_off, cur_elems)

        row_offset += cur_rows
        chunk_idx += 1

    for k in range(chunk_idx - _NUM_STREAMS, chunk_idx):
        if k < 0:
            continue
        slot = k % _NUM_STREAMS
        if pending[slot] is not None:
            prev_off, prev_elems = pending[slot]
            _streams[slot].synchronize()
            np.copyto(out[prev_off:prev_off + prev_elems], _h_out[slot][:prev_elems], casting="no")

    return out if len(shape) == 1 else out.reshape(shape)

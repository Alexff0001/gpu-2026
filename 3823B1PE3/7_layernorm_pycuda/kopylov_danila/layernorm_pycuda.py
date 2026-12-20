import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

_KERNEL_SRC = r"""
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        float wval = (lane < 8) ? smem[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            wval += __shfl_down_sync(0xffffffffu, wval, offset);
        }
        if (lane == 0) {
            smem[0] = wval;
        }
    }
    __syncthreads();
    return smem[0];
}

extern "C" __global__ void layernorm_kernel(float* __restrict__ data,
                                            const float* __restrict__ gamma,
                                            const float* __restrict__ beta,
                                            int row_size,
                                            float eps) {
    __shared__ float smem[8];
    float* row = data + static_cast<size_t>(blockIdx.x) * row_size;
    const int tid = threadIdx.x;

    float sum = 0.0f;
    if (row_size >= 4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int n4 = row_size >> 2;
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = row4[i];
            sum += v.x + v.y + v.z + v.w;
        }
    } else {
        for (int i = tid; i < row_size; i += blockDim.x) {
            sum += row[i];
        }
    }
    const float mean = block_reduce_sum(sum, smem) / static_cast<float>(row_size);

    float var = 0.0f;
    if (row_size >= 4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int n4 = row_size >> 2;
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = row4[i];
            const float d0 = v.x - mean;
            const float d1 = v.y - mean;
            const float d2 = v.z - mean;
            const float d3 = v.w - mean;
            var += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
    } else {
        for (int i = tid; i < row_size; i += blockDim.x) {
            const float d = row[i] - mean;
            var += d * d;
        }
    }
    const float inv_std = rsqrtf(block_reduce_sum(var, smem) / static_cast<float>(row_size) + eps);

    if (row_size >= 4) {
        float4* row4 = reinterpret_cast<float4*>(row);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        const float4* b4 = reinterpret_cast<const float4*>(beta);
        const int n4 = row_size >> 2;
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = row4[i];
            const float4 gv = g4[i];
            const float4 bv = b4[i];
            v.x = (v.x - mean) * inv_std * gv.x + bv.x;
            v.y = (v.y - mean) * inv_std * gv.y + bv.y;
            v.z = (v.z - mean) * inv_std * gv.z + bv.z;
            v.w = (v.w - mean) * inv_std * gv.w + bv.w;
            row4[i] = v;
        }
    } else {
        for (int i = tid; i < row_size; i += blockDim.x) {
            row[i] = (row[i] - mean) * inv_std * gamma[i] + beta[i];
        }
    }
}
"""

_CACHE = {
    "func": None,
    "d_buf": None,
    "buf_bytes": 0,
    "d_gamma": None,
    "d_beta": None,
    "param_bytes": 0,
    "streams": None,
    "h_in": None,
    "h_out": None,
    "d_chunks": None,
    "chunk_bytes": 0,
}


def _ensure_init():
    if _CACHE["func"] is None:
        cuda.init()
        if cuda.Context.get_current() is None:
            import pycuda.autoinit
        mod = SourceModule(_KERNEL_SRC, options=["-O3"], no_extern_c=True)
        _CACHE["func"] = mod.get_function("layernorm_kernel")


def _as_f32_contiguous(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags["C_CONTIGUOUS"]:
        return x
    return np.ascontiguousarray(x, dtype=np.float32)


def _ensure_params(g_arr, b_arr):
    param_bytes = g_arr.nbytes
    if param_bytes > _CACHE["param_bytes"]:
        if _CACHE["d_gamma"] is not None:
            _CACHE["d_gamma"].free()
        if _CACHE["d_beta"] is not None:
            _CACHE["d_beta"].free()
        _CACHE["d_gamma"] = cuda.mem_alloc(param_bytes)
        _CACHE["d_beta"] = cuda.mem_alloc(param_bytes)
        _CACHE["param_bytes"] = param_bytes
    cuda.memcpy_htod(_CACHE["d_gamma"], g_arr)
    cuda.memcpy_htod(_CACHE["d_beta"], b_arr)


def _ensure_pipeline(chunk_elems):
    chunk_bytes = chunk_elems * 4
    if _CACHE["streams"] is None:
        _CACHE["streams"] = [cuda.Stream(), cuda.Stream()]
    if chunk_bytes > _CACHE["chunk_bytes"]:
        if _CACHE["d_chunks"] is not None:
            for d in _CACHE["d_chunks"]:
                d.free()
        _CACHE["h_in"] = [cuda.pagelocked_empty(chunk_elems, dtype=np.float32),
                          cuda.pagelocked_empty(chunk_elems, dtype=np.float32)]
        _CACHE["h_out"] = [cuda.pagelocked_empty(chunk_elems, dtype=np.float32),
                           cuda.pagelocked_empty(chunk_elems, dtype=np.float32)]
        _CACHE["d_chunks"] = [cuda.mem_alloc(chunk_bytes), cuda.mem_alloc(chunk_bytes)]
        _CACHE["chunk_bytes"] = chunk_bytes


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    arr = _as_f32_contiguous(input)
    orig_shape = arr.shape
    if arr.size == 0:
        return np.empty(orig_shape, dtype=np.float32)

    g_arr = _as_f32_contiguous(gamma)
    b_arr = _as_f32_contiguous(beta)
    row_size = int(row_size)
    row_count = arr.size // row_size

    _ensure_init()
    _ensure_params(g_arr, b_arr)

    if arr.nbytes >= 16 * 1024 * 1024 and row_count >= 256:
        chunk_rows = max(1, min(row_count, (4 * 1024 * 1024) // row_size))
        chunk_elems = chunk_rows * row_size
        _ensure_pipeline(chunk_elems)

        flat_in = arr.ravel()
        out = np.empty(orig_shape, dtype=np.float32)
        flat_out = out.ravel()

        streams = _CACHE["streams"]
        h_in = _CACHE["h_in"]
        h_out = _CACHE["h_out"]
        d_chunks = _CACHE["d_chunks"]
        func = _CACHE["func"]

        offsets = list(range(0, row_count, chunk_rows))
        for idx, r0 in enumerate(offsets):
            s = idx & 1
            cur_rows = min(chunk_rows, row_count - r0)
            cur_elems = cur_rows * row_size
            e0 = r0 * row_size
            e1 = e0 + cur_elems

            if idx >= 2:
                streams[s].synchronize()
                pr0 = offsets[idx - 2]
                p_rows = min(chunk_rows, row_count - pr0)
                pe0 = pr0 * row_size
                pe1 = pe0 + p_rows * row_size
                np.copyto(flat_out[pe0:pe1], h_out[s][:p_rows * row_size])

            np.copyto(h_in[s][:cur_elems], flat_in[e0:e1])
            cuda.memcpy_htod_async(d_chunks[s], h_in[s][:cur_elems], stream=streams[s])
            func(
                d_chunks[s],
                _CACHE["d_gamma"],
                _CACHE["d_beta"],
                np.int32(row_size),
                np.float32(eps),
                block=(256, 1, 1),
                grid=(cur_rows, 1, 1),
                stream=streams[s],
            )
            cuda.memcpy_dtoh_async(h_out[s][:cur_elems], d_chunks[s], stream=streams[s])

        start_tail = max(0, len(offsets) - 2)
        for idx in range(start_tail, len(offsets)):
            s = idx & 1
            streams[s].synchronize()
            r0 = offsets[idx]
            cur_rows = min(chunk_rows, row_count - r0)
            e0 = r0 * row_size
            e1 = e0 + cur_rows * row_size
            np.copyto(flat_out[e0:e1], h_out[s][:cur_rows * row_size])

        return out

    buf_bytes = arr.nbytes
    if buf_bytes > _CACHE["buf_bytes"]:
        if _CACHE["d_buf"] is not None:
            _CACHE["d_buf"].free()
        _CACHE["d_buf"] = cuda.mem_alloc(buf_bytes)
        _CACHE["buf_bytes"] = buf_bytes

    cuda.memcpy_htod(_CACHE["d_buf"], arr)
    _CACHE["func"](
        _CACHE["d_buf"],
        _CACHE["d_gamma"],
        _CACHE["d_beta"],
        np.int32(row_size),
        np.float32(eps),
        block=(256, 1, 1),
        grid=(row_count, 1, 1),
    )

    out = np.empty(orig_shape, dtype=np.float32)
    cuda.memcpy_dtoh(out, _CACHE["d_buf"])
    return out

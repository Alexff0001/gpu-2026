import numpy as np
import pycuda.autoinit  # noqa: F401
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

_CUDA_SOURCE = """
#include <cuda_runtime.h>

__device__ __forceinline__ float WarpReduceSum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float BlockReduceSum(float val, float* shared_reduce) {
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    val = WarpReduceSum(val);
    if (lane == 0) {
        shared_reduce[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < num_warps) ? shared_reduce[lane] : 0.0f;
        val = WarpReduceSum(val);
        if (lane == 0) {
            shared_reduce[0] = val;
        }
    }
    __syncthreads();
    return shared_reduce[0];
}

extern "C" __global__ void LayerNormSharedKernel(
    float* __restrict__ data,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int row_size,
    float eps
) {
    extern __shared__ float smem[];
    float* reduce_buf = smem;
    float* row_cache = smem + 32;

    const size_t row_offset = static_cast<size_t>(blockIdx.x) * row_size;
    float* row_ptr = data + row_offset;

    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const float inv_n = 1.0f / static_cast<float>(row_size);

    float local_sum = 0.0f;
    if ((row_size & 3) == 0) {
        const int vec_count = row_size >> 2;
        const float4* __restrict__ in_vec = reinterpret_cast<const float4*>(row_ptr);
        float4* __restrict__ cache_vec = reinterpret_cast<float4*>(row_cache);
        for (int i = tid; i < vec_count; i += stride) {
            const float4 v = in_vec[i];
            cache_vec[i] = v;
            local_sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int i = tid; i < row_size; i += stride) {
            const float v = row_ptr[i];
            row_cache[i] = v;
            local_sum += v;
        }
    }

    const float mean = BlockReduceSum(local_sum, reduce_buf) * inv_n;

    float local_var = 0.0f;
    if ((row_size & 3) == 0) {
        const int vec_count = row_size >> 2;
        const float4* __restrict__ cache_vec = reinterpret_cast<const float4*>(row_cache);
        for (int i = tid; i < vec_count; i += stride) {
            const float4 v = cache_vec[i];
            const float d0 = v.x - mean;
            const float d1 = v.y - mean;
            const float d2 = v.z - mean;
            const float d3 = v.w - mean;
            local_var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        }
    } else {
        for (int i = tid; i < row_size; i += stride) {
            const float diff = row_cache[i] - mean;
            local_var += diff * diff;
        }
    }

    const float var = BlockReduceSum(local_var, reduce_buf) * inv_n;
    const float inv_std = rsqrtf(var + eps);

    if ((row_size & 3) == 0) {
        const int vec_count = row_size >> 2;
        const float4* __restrict__ cache_vec = reinterpret_cast<const float4*>(row_cache);
        const float4* __restrict__ gamma_vec = reinterpret_cast<const float4*>(gamma);
        const float4* __restrict__ beta_vec = reinterpret_cast<const float4*>(beta);
        float4* __restrict__ out_vec = reinterpret_cast<float4*>(row_ptr);
        for (int i = tid; i < vec_count; i += stride) {
            const float4 v = cache_vec[i];
            const float4 g = gamma_vec[i];
            const float4 b = beta_vec[i];
            float4 out;
            out.x = (v.x - mean) * inv_std * g.x + b.x;
            out.y = (v.y - mean) * inv_std * g.y + b.y;
            out.z = (v.z - mean) * inv_std * g.z + b.z;
            out.w = (v.w - mean) * inv_std * g.w + b.w;
            out_vec[i] = out;
        }
    } else {
        for (int i = tid; i < row_size; i += stride) {
            row_ptr[i] = (row_cache[i] - mean) * inv_std * gamma[i] + beta[i];
        }
    }
}

extern "C" __global__ void LayerNormGlobalFallbackKernel(
    float* __restrict__ data,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int row_size,
    float eps
) {
    __shared__ float reduce_buf[32];

    const size_t row_offset = static_cast<size_t>(blockIdx.x) * row_size;
    float* row_ptr = data + row_offset;

    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const float inv_n = 1.0f / static_cast<float>(row_size);

    float local_sum = 0.0f;
    for (int i = tid; i < row_size; i += stride) {
        local_sum += row_ptr[i];
    }
    const float mean = BlockReduceSum(local_sum, reduce_buf) * inv_n;

    float local_var = 0.0f;
    for (int i = tid; i < row_size; i += stride) {
        const float diff = row_ptr[i] - mean;
        local_var += diff * diff;
    }
    const float var = BlockReduceSum(local_var, reduce_buf) * inv_n;
    const float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < row_size; i += stride) {
        row_ptr[i] = (row_ptr[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}
"""

_MODULE = SourceModule(_CUDA_SOURCE, options=["-O3"], no_extern_c=True)
_KERNEL_SHARED = _MODULE.get_function("LayerNormSharedKernel")
_KERNEL_FALLBACK = _MODULE.get_function("LayerNormGlobalFallbackKernel")

_MAX_BLOCK_SIZE = 256
_MAX_SHARED_FLOATS = 11264

_GPU_CACHE = {
    "d_data": None,
    "data_bytes": 0,
    "d_gamma": None,
    "d_beta": None,
    "param_bytes": 0,
}


def _get_buffers(data_bytes: int, param_bytes: int):
    if data_bytes > _GPU_CACHE["data_bytes"]:
        if _GPU_CACHE["d_data"] is not None:
            _GPU_CACHE["d_data"].free()
        _GPU_CACHE["d_data"] = cuda.mem_alloc(data_bytes)
        _GPU_CACHE["data_bytes"] = data_bytes

    if param_bytes > _GPU_CACHE["param_bytes"]:
        if _GPU_CACHE["d_gamma"] is not None:
            _GPU_CACHE["d_gamma"].free()
        if _GPU_CACHE["d_beta"] is not None:
            _GPU_CACHE["d_beta"].free()
        _GPU_CACHE["d_gamma"] = cuda.mem_alloc(param_bytes)
        _GPU_CACHE["d_beta"] = cuda.mem_alloc(param_bytes)
        _GPU_CACHE["param_bytes"] = param_bytes

    return _GPU_CACHE["d_data"], _GPU_CACHE["d_gamma"], _GPU_CACHE["d_beta"]


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    input_arr = np.ascontiguousarray(input, dtype=np.float32)
    orig_shape = input_arr.shape
    flat_input = input_arr.ravel()

    if flat_input.size == 0 or row_size <= 0:
        return np.empty(orig_shape, dtype=np.float32)

    gamma_arr = np.ascontiguousarray(gamma, dtype=np.float32).ravel()
    beta_arr = np.ascontiguousarray(beta, dtype=np.float32).ravel()

    row_count = flat_input.size // row_size
    data_bytes = flat_input.nbytes
    param_bytes = gamma_arr.nbytes

    d_data, d_gamma, d_beta = _get_buffers(data_bytes, param_bytes)

    cuda.memcpy_htod_async(d_data, flat_input)
    cuda.memcpy_htod_async(d_gamma, gamma_arr)
    cuda.memcpy_htod_async(d_beta, beta_arr)

    block_size = _MAX_BLOCK_SIZE
    if row_size < _MAX_BLOCK_SIZE:
        block_size = 32
        while block_size < row_size:
            block_size <<= 1

    if row_size <= _MAX_SHARED_FLOATS:
        shared_bytes = (row_size + 32) * 4
        _KERNEL_SHARED(
            d_data,
            d_gamma,
            d_beta,
            np.int32(row_size),
            np.float32(eps),
            block=(block_size, 1, 1),
            grid=(row_count, 1, 1),
            shared=shared_bytes,
        )
    else:
        _KERNEL_FALLBACK(
            d_data,
            d_gamma,
            d_beta,
            np.int32(row_size),
            np.float32(eps),
            block=(block_size, 1, 1),
            grid=(row_count, 1, 1),
        )

    result = np.empty_like(flat_input)
    cuda.memcpy_dtoh(result, d_data)

    return result.reshape(orig_shape)

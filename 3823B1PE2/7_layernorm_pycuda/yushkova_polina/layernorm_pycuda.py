import numpy as np

import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule


_BLOCK_SIZE = 256
_KERNEL_SOURCE = r"""
extern "C" __global__ void layernorm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int row_size,
    float eps)
{
    __shared__ float shared_sum[8];
    __shared__ float shared_square_sum[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row_input = input + (size_t)row * row_size;
    float* row_output = output + (size_t)row * row_size;

    float local_sum = 0.0f;
    float local_square_sum = 0.0f;

    if ((row_size & 3) == 0) {
        const float4* input4 =
            reinterpret_cast<const float4*>(row_input);
        const float4* gamma4 =
            reinterpret_cast<const float4*>(gamma);
        const float4* beta4 =
            reinterpret_cast<const float4*>(beta);
        float4* output4 =
            reinterpret_cast<float4*>(row_output);
        const int vector_count = row_size >> 2;

        for (int i = tid; i < vector_count; i += blockDim.x) {
            float4 value = input4[i];
            local_sum += (value.x + value.y) + (value.z + value.w);
            local_square_sum +=
                (value.x * value.x + value.y * value.y) +
                (value.z * value.z + value.w * value.w);
        }
    } else {
        for (int i = tid; i < row_size; i += blockDim.x) {
            float value = row_input[i];
            local_sum += value;
            local_square_sum += value * value;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
        local_square_sum +=
            __shfl_xor_sync(0xffffffffu, local_square_sum, offset);
    }
    if (lane == 0) {
        shared_sum[warp] = local_sum;
        shared_square_sum[warp] = local_square_sum;
    }
    __syncthreads();

    if (warp == 0) {
        local_sum = lane < 8 ? shared_sum[lane] : 0.0f;
        local_square_sum =
            lane < 8 ? shared_square_sum[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            local_sum +=
                __shfl_xor_sync(0xffffffffu, local_sum, offset);
            local_square_sum +=
                __shfl_xor_sync(0xffffffffu, local_square_sum, offset);
        }
        if (lane == 0) {
            shared_sum[0] = local_sum;
            shared_square_sum[0] = local_square_sum;
        }
    }
    __syncthreads();

    const float mean = shared_sum[0] / row_size;
    const float variance =
        fmaxf(0.0f, shared_square_sum[0] / row_size - mean * mean);
    const float inverse_std = rsqrtf(variance + eps);

    if ((row_size & 3) == 0) {
        const float4* input4 =
            reinterpret_cast<const float4*>(row_input);
        const float4* gamma4 =
            reinterpret_cast<const float4*>(gamma);
        const float4* beta4 =
            reinterpret_cast<const float4*>(beta);
        float4* output4 =
            reinterpret_cast<float4*>(row_output);
        const int vector_count = row_size >> 2;

        for (int i = tid; i < vector_count; i += blockDim.x) {
            float4 value = input4[i];
            float4 scale = gamma4[i];
            float4 shift = beta4[i];
            output4[i] = make_float4(
                (value.x - mean) * inverse_std * scale.x + shift.x,
                (value.y - mean) * inverse_std * scale.y + shift.y,
                (value.z - mean) * inverse_std * scale.z + shift.z,
                (value.w - mean) * inverse_std * scale.w + shift.w);
        }
    } else {
        for (int i = tid; i < row_size; i += blockDim.x) {
            row_output[i] =
                (row_input[i] - mean) * inverse_std * gamma[i] + beta[i];
        }
    }
}
"""

_module = None
_kernel = None
_stream = None
_buffers = {
    "input": None,
    "output": None,
    "gamma": None,
    "beta": None,
    "element_capacity": 0,
    "parameter_capacity": 0,
}


def _init():
    global _module, _kernel, _stream
    if _module is None:
        _module = SourceModule(
            _KERNEL_SOURCE,
            no_extern_c=True,
            options=["-O3", "--use_fast_math"])
        _kernel = _module.get_function("layernorm_kernel")
        _stream = cuda.Stream()


def _ensure_buffers(element_count, row_size):
    if element_count > _buffers["element_capacity"]:
        old_input = _buffers["input"]
        old_output = _buffers["output"]
        _buffers["input"] = cuda.mem_alloc(
            element_count * np.dtype(np.float32).itemsize)
        _buffers["output"] = cuda.mem_alloc(
            element_count * np.dtype(np.float32).itemsize)
        _buffers["element_capacity"] = element_count
        if old_input is not None:
            old_input.free()
        if old_output is not None:
            old_output.free()

    if row_size > _buffers["parameter_capacity"]:
        old_gamma = _buffers["gamma"]
        old_beta = _buffers["beta"]
        parameter_bytes = row_size * np.dtype(np.float32).itemsize
        _buffers["gamma"] = cuda.mem_alloc(parameter_bytes)
        _buffers["beta"] = cuda.mem_alloc(parameter_bytes)
        _buffers["parameter_capacity"] = row_size
        if old_gamma is not None:
            old_gamma.free()
        if old_beta is not None:
            old_beta.free()


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization independently to each row.
    """
    try:
        row_size = int(row_size)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("row_size must be a positive integer") from error
    if row_size <= 0:
        raise ValueError("row_size must be a positive integer")

    eps = float(eps)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")

    input_array = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    gamma_array = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    beta_array = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)

    if input_array.size % row_size != 0:
        raise ValueError("input size must be divisible by row_size")
    if gamma_array.size != row_size or beta_array.size != row_size:
        raise ValueError("gamma and beta must have length row_size")
    if input_array.size == 0:
        return np.empty(0, dtype=np.float32)

    row_count = input_array.size // row_size
    if row_size > np.iinfo(np.int32).max:
        raise ValueError("row_size exceeds the supported CUDA range")
    if row_count > np.iinfo(np.int32).max:
        raise ValueError("row count exceeds the supported CUDA range")

    _init()
    _ensure_buffers(input_array.size, row_size)
    cuda.memcpy_htod_async(_buffers["input"], input_array, _stream)
    cuda.memcpy_htod_async(_buffers["gamma"], gamma_array, _stream)
    cuda.memcpy_htod_async(_buffers["beta"], beta_array, _stream)

    _kernel(
        _buffers["input"],
        _buffers["gamma"],
        _buffers["beta"],
        _buffers["output"],
        np.int32(row_size),
        np.float32(eps),
        block=(_BLOCK_SIZE, 1, 1),
        grid=(row_count, 1, 1),
        stream=_stream)

    output = np.empty_like(input_array)
    cuda.memcpy_dtoh_async(output, _buffers["output"], _stream)
    _stream.synchronize()
    return output

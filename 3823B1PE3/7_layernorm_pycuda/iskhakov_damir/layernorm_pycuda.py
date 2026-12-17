# layernorm_pycuda.py
import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

cuda.init()
if cuda.Context.get_current() is None:
    import pycuda.autoinit  # noqa: F401

_SRC = r"""
#define WARPS_PER_BLOCK 8

__device__ void block_reduce_pair(float &sum, float &square_sum,
                                  float *shared_sums, float *shared_square_sums,
                                  int lane, int warp) {
    #pragma unroll
    for (unsigned offset = 16; offset; offset >>= 1) {
        sum        += __shfl_down_sync(0xffffffffu, sum,        offset);
        square_sum += __shfl_down_sync(0xffffffffu, square_sum, offset);
    }
    if (!lane) {
        shared_sums[warp] = sum;
        shared_square_sums[warp] = square_sum;
    }
    __syncthreads();
    if (!warp) {
        sum        = lane < WARPS_PER_BLOCK ? shared_sums[lane]        : 0.0f;
        square_sum = lane < WARPS_PER_BLOCK ? shared_square_sums[lane] : 0.0f;
        #pragma unroll
        for (unsigned offset = 16; offset; offset >>= 1) {
            sum        += __shfl_down_sync(0xffffffffu, sum,        offset);
            square_sum += __shfl_down_sync(0xffffffffu, square_sum, offset);
        }
        if (!lane) {
            shared_sums[0] = sum;
            shared_square_sums[0] = square_sum;
        }
    }
    __syncthreads();
    sum = shared_sums[0];
    square_sum = shared_square_sums[0];
}

__global__ void layernorm(const float *__restrict__ input,
                          const float *__restrict__ gamma,
                          const float *__restrict__ beta,
                          float *__restrict__ output,
                          int row_size, int use_vectorization, float eps) {
    const size_t row_offset = (size_t)blockIdx.x * row_size;
    const float *input_row = input + row_offset;
    float *output_row = output + row_offset;
    const float4 *gamma_vectorized = (const float4 *)gamma;
    const float4 *beta_vectorized = (const float4 *)beta;
    __shared__ float shared_sums[WARPS_PER_BLOCK];
    __shared__ float shared_square_sums[WARPS_PER_BLOCK];

    const float reference = input_row[0];
    float sum = 0.0f, square_sum = 0.0f;
    if (use_vectorization) {
        const float4 *input_vectorized = (const float4 *)input_row;
        for (int vector_index = threadIdx.x; vector_index < row_size / 4; vector_index += blockDim.x) {
            const float4 value = input_vectorized[vector_index];
            sum += (value.x - reference) + (value.y - reference)
                 + (value.z - reference) + (value.w - reference);
            square_sum += (value.x - reference) * (value.x - reference)
                        + (value.y - reference) * (value.y - reference)
                        + (value.z - reference) * (value.z - reference)
                        + (value.w - reference) * (value.w - reference);
        }
    } else {
        for (int element_index = threadIdx.x; element_index < row_size; element_index += blockDim.x) {
            const float difference = input_row[element_index] - reference;
            sum += difference;
            square_sum += difference * difference;
        }
    }
    block_reduce_pair(sum, square_sum, shared_sums, shared_square_sums,
                      threadIdx.x & 31, threadIdx.x >> 5);

    const float centered_sum = sum / row_size;
    const float mean = reference + centered_sum;
    const float variance = fmaxf(square_sum / row_size - centered_sum * centered_sum, 0.0f);
    const float inverse_std = rsqrtf(variance + eps);

    if (use_vectorization) {
        const float4 *input_vectorized = (const float4 *)input_row;
        float4 *output_vectorized = (float4 *)output_row;
        for (int vector_index = threadIdx.x; vector_index < row_size / 4; vector_index += blockDim.x) {
            const float4 value = input_vectorized[vector_index];
            const float4 gamma_value = gamma_vectorized[vector_index];
            const float4 beta_value = beta_vectorized[vector_index];
            float4 result;
            result.x = (value.x - mean) * inverse_std * gamma_value.x + beta_value.x;
            result.y = (value.y - mean) * inverse_std * gamma_value.y + beta_value.y;
            result.z = (value.z - mean) * inverse_std * gamma_value.z + beta_value.z;
            result.w = (value.w - mean) * inverse_std * gamma_value.w + beta_value.w;
            output_vectorized[vector_index] = result;
        }
    } else {
        for (int element_index = threadIdx.x; element_index < row_size; element_index += blockDim.x)
            output_row[element_index] = (input_row[element_index] - mean)
                * inverse_std * gamma[element_index] + beta[element_index];
    }
}
"""

_context = None
_kernel = None
_device_buffers = [None, None, None, None]
_buffer_capacities = [0, 0, 0, 0]


def _get_device_buffer(buffer_index, required_bytes, data_to_upload=None):
    if required_bytes > _buffer_capacities[buffer_index]:
        _device_buffers[buffer_index] = cuda.mem_alloc(required_bytes)
        _buffer_capacities[buffer_index] = required_bytes
    if data_to_upload is not None:
        cuda.memcpy_htod(_device_buffers[buffer_index], data_to_upload)
    return _device_buffers[buffer_index]


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization to each row of the input matrix.

    Parameters
    ----------
    input : list or numpy.ndarray of float
        Flattened matrix in row-major order. Its length must be divisible by row_size.
    gamma, beta : list or numpy.ndarray of float
        Scale / shift parameters, length = row_size.
    row_size : int
        Number of features per row.
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    numpy.ndarray
        Flattened matrix of the same shape as input, containing the row-wise
        normalized results.
    """
    global _context, _kernel

    input_values = np.ascontiguousarray(np.asarray(input, dtype=np.float32).ravel())
    gamma_values = np.ascontiguousarray(np.asarray(gamma, dtype=np.float32).ravel())
    beta_values = np.ascontiguousarray(np.asarray(beta, dtype=np.float32).ravel())

    element_count = input_values.size
    if row_size <= 0 or element_count % row_size:
        raise ValueError(
            f"input length must be divisible by row_size, got {element_count} / {row_size}"
        )
    if gamma_values.size != row_size or beta_values.size != row_size:
        raise ValueError("gamma and beta must have length equal to row_size")
    if element_count == 0:
        return input_values.copy()

    context = cuda.Context.get_current()
    if _kernel is None or context != _context:
        _kernel = SourceModule(_SRC, options=["-O3"]).get_function("layernorm")
        _context = context

    row_count = element_count // row_size
    use_vectorization = row_size % 4 == 0 and input_values.ctypes.data % 16 == 0

    device_input = _get_device_buffer(0, input_values.nbytes, input_values)
    device_gamma = _get_device_buffer(1, gamma_values.nbytes, gamma_values)
    device_beta = _get_device_buffer(2, beta_values.nbytes, beta_values)
    device_output = _get_device_buffer(3, input_values.nbytes)

    _kernel(device_input, device_gamma, device_beta, device_output,
            np.int32(row_size), np.int32(use_vectorization), np.float32(eps),
            grid=(row_count,), block=(256, 1, 1))

    output_values = np.empty_like(input_values)
    cuda.memcpy_dtoh(output_values, device_output)

    if isinstance(input, np.ndarray) and input.ndim > 1:
        output_values = output_values.reshape(input.shape)
    return output_values

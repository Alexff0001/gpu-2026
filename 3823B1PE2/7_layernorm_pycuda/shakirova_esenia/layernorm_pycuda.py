import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import context_dependent_memoize

_THREADS = 256


@context_dependent_memoize
def _kernel():
    return SourceModule(r"""
    __device__ float sum_block(float value, float* scratch) {
        unsigned lane = threadIdx.x;
        scratch[lane] = value;
        __syncthreads();
        for (unsigned stride = blockDim.x / 2; stride; stride /= 2) {
            if (lane < stride) scratch[lane] += scratch[lane + stride];
            __syncthreads();
        }
        float total = scratch[0];
        __syncthreads();
        return total;
    }

    __global__ void normalize(const float* input, const float* gamma,
                              const float* beta, float* output, int width, float eps) {
        __shared__ float scratch[256];
        size_t offset = (size_t)blockIdx.x * width;
        float sum = 0;
        for (int col = threadIdx.x; col < width; col += blockDim.x)
            sum += input[offset + col];
        float mean = sum_block(sum, scratch) / width;
        float squared = 0;
        for (int col = threadIdx.x; col < width; col += blockDim.x) {
            float centered = input[offset + col] - mean;
            squared = fmaf(centered, centered, squared);
        }
        float inv_std = rsqrtf(sum_block(squared, scratch) / width + eps);
        for (int col = threadIdx.x; col < width; col += blockDim.x)
            output[offset + col] = fmaf((input[offset + col] - mean) * inv_std,
                                        gamma[col], beta[col]);
    }
    """).get_function("normalize")


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    values = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    scale = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    shift = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    if row_size <= 0 or values.size % row_size or scale.size != row_size or shift.size != row_size:
        raise ValueError("Invalid LayerNorm dimensions")
    output = np.empty_like(values)
    if output.size:
        _kernel()(cuda.In(values), cuda.In(scale), cuda.In(shift), cuda.Out(output),
                  np.int32(row_size), np.float32(eps),
                  block=(_THREADS, 1, 1), grid=(values.size // row_size, 1))
    return output

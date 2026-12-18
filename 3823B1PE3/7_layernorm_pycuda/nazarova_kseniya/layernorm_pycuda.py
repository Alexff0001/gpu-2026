import numpy as np
import pycuda.autoinit
from pycuda import gpuarray
from pycuda.compiler import SourceModule
from pycuda.tools import context_dependent_memoize


SOURCE = r"""
__global__ void standardize(float *values, const float *gain, const float *bias,
                            int width, float epsilon)
{
    __shared__ float parts[256];
    const int tid = threadIdx.x;
    float *line = values + (size_t)blockIdx.x * width;
    float mean = 0.f;
    float variance = 0.f;

    // First average the inputs, then average the squared deviations.
    for (int pass = 0; pass < 2; ++pass) {
        float subtotal = 0.f;
        for (int j = tid; j < width; j += blockDim.x) {
            float delta = line[j] - mean;
            subtotal += pass == 0 ? delta : delta * delta;
        }
        parts[tid] = subtotal;
        __syncthreads();
        for (int offset = blockDim.x / 2; offset; offset /= 2) {
            if (tid < offset) parts[tid] += parts[tid + offset];
            __syncthreads();
        }
        if (pass == 0) mean = parts[0] / width;
        else variance = parts[0] / width;
        __syncthreads();
    }
    const float factor = rsqrtf(variance + epsilon);
    for (int j = tid; j < width; j += blockDim.x)
        line[j] = (line[j] - mean) * factor * gain[j] + bias[j];
}
"""


@context_dependent_memoize
def _kernel():
    return SourceModule(SOURCE).get_function("standardize")


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Apply LayerNorm independently to each row of a flat matrix."""
    def vector(items):
        return np.asarray(items, dtype=np.float32).ravel()

    x, gain, bias = map(vector, (input, gamma, beta))
    if row_size < 1 or x.size % row_size:
        raise ValueError("Invalid row width")
    if gain.size != row_size or bias.size != row_size:
        raise ValueError("Expected one gain and bias per column")
    if not x.size:
        return x.copy()

    rows = int(x.size // row_size)
    values = gpuarray.to_gpu(x)
    weights = gpuarray.to_gpu(gain)
    shifts = gpuarray.to_gpu(bias)
    _kernel()(values.gpudata, weights.gpudata, shifts.gpudata,
              np.int32(row_size), np.float32(eps),
              block=(256, 1, 1), grid=(rows, 1))
    return values.get()

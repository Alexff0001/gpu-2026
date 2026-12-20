from threading import Lock

import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import context_dependent_memoize


_SOURCE = r"""
__device__ float block_sum(float value, float* warp_sums) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;

    for (int step = 16; step > 0; step /= 2) {
        value += __shfl_down_sync(0xffffffff, value, step);
    }
    if (lane == 0) {
        warp_sums[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = lane < blockDim.x / 32 ? warp_sums[lane] : 0.0f;
        for (int step = 16; step > 0; step /= 2) {
            value += __shfl_down_sync(0xffffffff, value, step);
        }
        if (lane == 0) {
            warp_sums[0] = value;
        }
    }
    __syncthreads();
    return warp_sums[0];
}

__global__ void normalize(float* data, const float* gamma, const float* beta,
                          int columns, float eps) {
    __shared__ float mean_sums[8];
    __shared__ float variance_sums[8];

    float* const row = data + (size_t)blockIdx.x * columns;
    const float inv_columns = 1.0f / columns;
    const float anchor = row[0];
    float sum = 0.0f;

    for (int i = threadIdx.x; i < columns; i += blockDim.x) {
        sum += row[i] - anchor;
    }
    const float mean = block_sum(sum, mean_sums) * inv_columns;

    float squares = 0.0f;
    for (int i = threadIdx.x; i < columns; i += blockDim.x) {
        const float delta = (row[i] - anchor) - mean;
        squares = fmaf(delta, delta, squares);
    }
    const float inv_std = rsqrtf(fmaf(block_sum(squares, variance_sums), inv_columns, eps));

    for (int i = threadIdx.x; i < columns; i += blockDim.x) {
        const float normalized = ((row[i] - anchor) - mean) * inv_std;
        row[i] = fmaf(normalized, gamma[i], beta[i]);
    }
}
"""


class _LayerNorm:
    def __init__(self):
        self.kernel = SourceModule(_SOURCE).get_function("normalize")
        self.lock = Lock()
        self.data = self.gamma = self.beta = None
        self.data_bytes = self.parameter_bytes = 0

    def reserve(self, data_bytes, parameter_bytes):
        if self.data_bytes < data_bytes:
            self.data = None
            self.data_bytes = 0
            self.data = cuda.mem_alloc(data_bytes)
            self.data_bytes = data_bytes
        if self.parameter_bytes < parameter_bytes:
            self.gamma = self.beta = None
            self.parameter_bytes = 0
            self.gamma = cuda.mem_alloc(parameter_bytes)
            self.beta = cuda.mem_alloc(parameter_bytes)
            self.parameter_bytes = parameter_bytes


@context_dependent_memoize
def _state():
    return _LayerNorm()


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    values = np.asarray(input, dtype=np.float32).ravel()
    scale = np.asarray(gamma, dtype=np.float32).ravel()
    shift = np.asarray(beta, dtype=np.float32).ravel()
    if row_size <= 0 or values.size % row_size or scale.size != row_size or shift.size != row_size:
        raise ValueError("Invalid row or parameter dimensions")

    output = np.empty_like(values)
    if values.size == 0:
        return output

    cuda.init()
    if cuda.Context.get_current() is None:
        import pycuda.autoinit

    state = _state()
    threads = 32 if row_size <= 32 else 256
    with state.lock:
        state.reserve(values.nbytes, scale.nbytes)
        cuda.memcpy_htod(state.data, values)
        cuda.memcpy_htod(state.gamma, scale)
        cuda.memcpy_htod(state.beta, shift)
        state.kernel(
            state.data, state.gamma, state.beta, np.int32(row_size), np.float32(eps),
            block=(threads, 1, 1), grid=(values.size // row_size, 1, 1),
        )
        cuda.memcpy_dtoh(output, state.data)
    return output

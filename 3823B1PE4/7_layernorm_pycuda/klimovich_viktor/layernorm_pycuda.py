import numpy as np
import pycuda.autoinit
import pycuda.driver as drv
from pycuda.compiler import SourceModule

MAX_BLOCK_SIZE = 256

module = SourceModule("""
__global__ void layernorm(const float* input, const float* gamma, const float* beta,
                          float* output, int row_size, float eps) {
    extern __shared__ float shared[];

    const float* row_input = input + (size_t)blockIdx.x * row_size;
    float* row_output = output + (size_t)blockIdx.x * row_size;
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x) {
        sum += row_input[i];
    }
    shared[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    float mean = shared[0] / row_size;
    __syncthreads();

    float square_sum = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x) {
        float diff = row_input[i] - mean;
        square_sum += diff * diff;
    }
    shared[tid] = square_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    float inv_std = rsqrtf(shared[0] / row_size + eps);

    for (int i = tid; i < row_size; i += blockDim.x) {
        row_output[i] = gamma[i] * (row_input[i] - mean) * inv_std + beta[i];
    }
}
""")
layernorm_kernel = module.get_function("layernorm")


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    input = np.ascontiguousarray(input, dtype=np.float32).ravel()
    gamma = np.ascontiguousarray(gamma, dtype=np.float32).ravel()
    beta = np.ascontiguousarray(beta, dtype=np.float32).ravel()
    output = np.empty_like(input)
    if input.size == 0:
        return output

    row_count = input.size // row_size
    block_size = 1
    while block_size * 2 <= row_size and block_size * 2 <= MAX_BLOCK_SIZE:
        block_size *= 2

    layernorm_kernel(
        drv.In(input), drv.In(gamma), drv.In(beta), drv.Out(output),
        np.int32(row_size), np.float32(eps),
        block=(block_size, 1, 1), grid=(row_count, 1),
        shared=block_size * 4)
    return output


def layernorm_reference(input, gamma, beta, row_size, eps=1e-5):
    x = np.asarray(input, dtype=np.float64).reshape(-1, row_size)
    mean = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return (gamma * (x - mean) / np.sqrt(var + eps) + beta).ravel()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    ok = True
    for row_size in (1, 2, 4, 32, 256, 512, 1024, 4096):
        for row_count in (1, 3, 16):
            x = rng.uniform(-10, 10, row_size * row_count).astype(np.float32)
            gamma = rng.uniform(0.5, 2.0, row_size).astype(np.float32)
            beta = rng.uniform(-1, 1, row_size).astype(np.float32)
            result = layernorm_pycuda(x, gamma, beta, row_size)
            ok &= result.dtype == np.float32 and result.size == x.size
            ok &= np.allclose(result, layernorm_reference(x, gamma, beta, row_size), atol=1e-3, rtol=1e-3)

    ones = np.ones(8, dtype=np.float32)
    zeros = np.zeros(8, dtype=np.float32)
    constant = np.full(16, 3.0, dtype=np.float32)
    ok &= np.allclose(layernorm_pycuda(constant, ones, zeros, 8), 0.0, atol=1e-3)
    ok &= np.allclose(layernorm_pycuda([1, 2, 3, 4, 5, 6, 7, 8], ones, zeros, 8),
                      layernorm_reference([1, 2, 3, 4, 5, 6, 7, 8], ones, zeros, 8), atol=1e-4)
    ok &= layernorm_pycuda([], ones, zeros, 8).size == 0
    print("correctness:", "OK" if ok else "FAIL")

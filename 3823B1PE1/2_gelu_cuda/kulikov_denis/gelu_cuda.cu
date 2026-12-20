#include "gelu_cuda.h"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

constexpr int BLOCK_SIZE = 256;
constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
constexpr float ALPHA_COEFF = 0.044715f;

__device__ __forceinline__ float compute_gelu_device(float val) {
    const float cubic = val * val * val;
    const float inner_term = SQRT_2_OVER_PI * (val + ALPHA_COEFF * cubic);

    const float exp_val = __expf(2.0f * inner_term);
    const float tanh_approx = 1.0f - 2.0f / (exp_val + 1.0f);

    return 0.5f * val * (1.0f + tanh_approx);
}

__global__ void apply_gelu_kernel(const float* __restrict__ src,
                                  float* __restrict__ dst,
                                  size_t total_elements) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (size_t i = idx; i < total_elements; i += stride) {
        dst[i] = compute_gelu_device(src[i]);
    }
}

void verify_cuda(cudaError_t status, const char* context_msg) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA Error [") + context_msg + "]: " + cudaGetErrorString(status));
    }
}

struct GPUMemoryPool {
    float* buffer_ptr = nullptr;
    size_t allocated_size = 0;

    void allocate_if_needed(size_t required_count) {
        if (required_count > allocated_size) {
            if (buffer_ptr != nullptr) {
                verify_cuda(cudaFree(buffer_ptr), "freeing old buffer");
            }
            verify_cuda(cudaMalloc(&buffer_ptr, required_count * sizeof(float)), "allocating new buffer");
            allocated_size = required_count;
        }
    }

    ~GPUMemoryPool() {
        if (buffer_ptr != nullptr) {
            cudaFree(buffer_ptr);
        }
    }
};

static GPUMemoryPool d_input_pool;
static GPUMemoryPool d_output_pool;

} // anonymous namespace

std::vector<float> GeluCUDA(const std::vector<float>& host_input) {
    const size_t n = host_input.size();
    std::vector<float> host_output(n);

    if (n == 0) return host_output;

    d_input_pool.allocate_if_needed(n);
    d_output_pool.allocate_if_needed(n);

    const size_t byte_count = n * sizeof(float);

    verify_cuda(cudaMemcpyAsync(d_input_pool.buffer_ptr, host_input.data(), byte_count,
                                cudaMemcpyHostToDevice, 0), "H2D transfer");

    const int num_blocks = static_cast<int>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);

    apply_gelu_kernel<<<num_blocks, BLOCK_SIZE, 0, 0>>>(
        d_input_pool.buffer_ptr,
        d_output_pool.buffer_ptr,
        n
    );

    verify_cuda(cudaGetLastError(), "kernel launch");

    verify_cuda(cudaMemcpyAsync(host_output.data(), d_output_pool.buffer_ptr, byte_count,
                                cudaMemcpyDeviceToHost, 0), "D2H transfer");

    verify_cuda(cudaDeviceSynchronize(), "device sync");

    return host_output;
}

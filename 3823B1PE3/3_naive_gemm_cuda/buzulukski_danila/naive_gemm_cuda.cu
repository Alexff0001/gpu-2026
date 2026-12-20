#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

__global__ void NaiveGemmKernelVec4(const float* __restrict__ a,
                                    const float* __restrict__ b,
                                    float* __restrict__ c,
                                    int n) {
    const int col_vec = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int n_vec4 = n >> 2;

    if (row >= n || col_vec >= n_vec4) {
        return;
    }

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* __restrict__ a_row = a + static_cast<std::size_t>(row) * n;
    const float4* __restrict__ b_vec = reinterpret_cast<const float4*>(b);

#pragma unroll 8
    for (int k = 0; k < n; ++k) {
        const float a_val = a_row[k];
        const float4 b_val = b_vec[static_cast<std::size_t>(k) * n_vec4 + col_vec];
        sum.x += a_val * b_val.x;
        sum.y += a_val * b_val.y;
        sum.z += a_val * b_val.z;
        sum.w += a_val * b_val.w;
    }

    float4* __restrict__ c_vec = reinterpret_cast<float4*>(c);
    c_vec[static_cast<std::size_t>(row) * n_vec4 + col_vec] = sum;
}

__global__ void NaiveGemmKernelScalar(const float* __restrict__ a,
                                      const float* __restrict__ b,
                                      float* __restrict__ c,
                                      int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= n || col >= n) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += a[row * n + k] * b[k * n + col];
    }
    c[row * n + col] = sum;
}

class DeviceBuffer {
public:
    float* ptr = nullptr;
    std::size_t capacity_bytes = 0;

    float* Get(std::size_t required_bytes) {
        if (required_bytes > capacity_bytes) {
            if (ptr != nullptr) {
                cudaFree(ptr);
            }
            cudaMalloc(&ptr, required_bytes);
            capacity_bytes = required_bytes;
        }
        return ptr;
    }

    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
};

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0 || a.empty() || b.empty()) {
        return {};
    }

    const std::size_t elements = static_cast<std::size_t>(n) * n;
    const std::size_t matrix_bytes = elements * sizeof(float);

    static DeviceBuffer d_buffer;
    float* d_a = d_buffer.Get(matrix_bytes * 3);
    float* d_b = d_a + elements;
    float* d_c = d_b + elements;

    cudaMemcpyAsync(d_a, a.data(), matrix_bytes, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_b, b.data(), matrix_bytes, cudaMemcpyHostToDevice, 0);

    if (n >= 4) {
        const int n_vec4 = n >> 2;
        constexpr int kBlockX = 32;
        constexpr int kBlockY = 8;
        const dim3 block(kBlockX, kBlockY);
        const dim3 grid((n_vec4 + kBlockX - 1) / kBlockX,
                        (n + kBlockY - 1) / kBlockY);

        NaiveGemmKernelVec4<<<grid, block, 0, 0>>>(d_a, d_b, d_c, n);
    } else {
        const dim3 block(n, n);
        const dim3 grid(1, 1);
        NaiveGemmKernelScalar<<<grid, block, 0, 0>>>(d_a, d_b, d_c, n);
    }

    std::vector<float> c(elements);

    cudaMemcpy(c.data(), d_c, matrix_bytes, cudaMemcpyDeviceToHost);

    return c;
}

#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>

namespace {

void Check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float* data = nullptr;
    std::size_t capacity = 0;
    int device = -1;

    ~DeviceBuffer() {
        if (data) {
            cudaFree(data);
        }
    }

    void Reserve(std::size_t count) {
        int current;
        Check(cudaGetDevice(&current));
        if (device == current && count <= capacity) {
            return;
        }
        if (data) {
            Check(cudaFree(data));
            data = nullptr;
            capacity = 0;
        }
        Check(cudaMalloc(&data, count * sizeof(float)));
        device = current;
        capacity = count;
    }
};

void Validate(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0 || a.size() != std::size_t(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("Invalid matrix dimensions");
    }
}

constexpr int rows = 8;

__global__ void GemmRegisters(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ c, int n) {
    const int row = (blockIdx.y * blockDim.y + threadIdx.y) * rows;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    float4 sums[rows] = {};

#pragma unroll 4
    for (int k = 0; k < n; ++k) {
        const float4 value = *reinterpret_cast<const float4*>(b + std::size_t(k) * n + col);
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            const float scalar = a[std::size_t(row + i) * n + k];
            sums[i].x = fmaf(scalar, value.x, sums[i].x);
            sums[i].y = fmaf(scalar, value.y, sums[i].y);
            sums[i].z = fmaf(scalar, value.z, sums[i].z);
            sums[i].w = fmaf(scalar, value.w, sums[i].w);
        }
    }

#pragma unroll
    for (int i = 0; i < rows; ++i) {
        *reinterpret_cast<float4*>(c + std::size_t(row + i) * n + col) = sums[i];
    }
}

__global__ void GemmScalar(const float* __restrict__ a, const float* __restrict__ b,
                           float* __restrict__ c, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) {
        return;
    }
    const std::size_t offset = std::size_t(row) * n;
    float sum = 0.0f;
#pragma unroll 4
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[offset + k], b[std::size_t(k) * n + col], sum);
    }
    c[offset + col] = sum;
}

}

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b, int n) {
    Validate(a, b, n);
    if (n == 0) {
        return {};
    }

    const std::size_t count = a.size();
    const std::size_t bytes = count * sizeof(float);
    thread_local DeviceBuffer buffer;
    buffer.Reserve(3 * count);
    float* const d_a = buffer.data;
    float* const d_b = d_a + count;
    float* const d_c = d_b + count;
    Check(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    if (n % 128 == 0) {
        const dim3 block(32, 4);
        const dim3 grid(n / (block.x * 4), n / (block.y * rows));
        GemmRegisters<<<grid, block>>>(d_a, d_b, d_c, n);
    } else {
        const dim3 block(16, 16);
        const dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);
        GemmScalar<<<grid, block>>>(d_a, d_b, d_c, n);
    }
    Check(cudaGetLastError());

    std::vector<float> output(count);
    Check(cudaMemcpy(output.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    return output;
}

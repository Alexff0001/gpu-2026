#include "block_gemm_cuda.h"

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

constexpr int tile = 64;
constexpr int depth = 16;
constexpr int column_threads = 16;
constexpr int row_threads = 8;
constexpr int threads = column_threads * row_threads;

template <bool FullTile>
__global__ void GemmTiled(const float* __restrict__ a, const float* __restrict__ b,
                          float* __restrict__ c, int n) {
    __shared__ float a_tile[depth][tile + 1];
    __shared__ float b_tile[depth][tile];

    const int row_start = blockIdx.y * tile;
    const int col_start = blockIdx.x * tile;
    const int local_col = threadIdx.x % column_threads;
    const int local_row = threadIdx.x / column_threads;
    float sums[tile / row_threads][tile / column_threads] = {};

    for (int k = 0; k < n; k += depth) {
#pragma unroll
        for (int offset = 0; offset < tile * depth; offset += threads) {
            const int i = threadIdx.x + offset;
            const int a_row = row_start + i / depth;
            const int a_col = k + i % depth;
            const int b_row = k + i / tile;
            const int b_col = col_start + i % tile;
            a_tile[i % depth][i / depth] = FullTile || (a_row < n && a_col < n)
                ? a[std::size_t(a_row) * n + a_col] : 0.0f;
            b_tile[i / tile][i % tile] = FullTile || (b_row < n && b_col < n)
                ? b[std::size_t(b_row) * n + b_col] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < depth; ++step) {
            float values[tile / column_threads];
#pragma unroll
            for (int j = 0; j < tile / column_threads; ++j) {
                values[j] = b_tile[step][local_col + j * column_threads];
            }
#pragma unroll
            for (int i = 0; i < tile / row_threads; ++i) {
                const float scalar = a_tile[step][local_row + i * row_threads];
#pragma unroll
                for (int j = 0; j < tile / column_threads; ++j) {
                    sums[i][j] = fmaf(scalar, values[j], sums[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < tile / row_threads; ++i) {
        const int row = row_start + local_row + i * row_threads;
#pragma unroll
        for (int j = 0; j < tile / column_threads; ++j) {
            const int col = col_start + local_col + j * column_threads;
            if (FullTile || (row < n && col < n)) {
                c[std::size_t(row) * n + col] = sums[i][j];
            }
        }
    }
}

}

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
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

    const unsigned blocks = (static_cast<unsigned>(n) + tile - 1) / tile;
    const dim3 grid(blocks, blocks);
    if (n % tile == 0) {
        GemmTiled<true><<<grid, threads>>>(d_a, d_b, d_c, n);
    } else {
        GemmTiled<false><<<grid, threads>>>(d_a, d_b, d_c, n);
    }
    Check(cudaGetLastError());

    std::vector<float> output(count);
    Check(cudaMemcpy(output.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    return output;
}

#include "block_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

constexpr int kTileSize = 32;
constexpr int kBlockRows = 8;

__global__ void BlockGemmKernel32(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c,
                                  int n) {
    __shared__ float tile_a[kTileSize][kTileSize + 1];
    __shared__ float tile_b[kTileSize][kTileSize + 1];

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7

    const int block_row = blockIdx.y * kTileSize;
    const int block_col = blockIdx.x * kTileSize;
    const int col = block_col + tx;

    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int num_tiles = n / kTileSize;
    for (int t = 0; t < num_tiles; ++t) {
        const int tile_offset = t * kTileSize;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int local_row = ty + i * kBlockRows;
            tile_a[local_row][tx] = a[static_cast<std::size_t>(block_row + local_row) * n + (tile_offset + tx)];
            tile_b[local_row][tx] = b[static_cast<std::size_t>(tile_offset + local_row) * n + col];
        }

        __syncthreads();

#pragma unroll
        for (int k = 0; k < kTileSize; ++k) {
            const float b_val = tile_b[k][tx];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum[i] = fmaf(tile_a[ty + i * kBlockRows][k], b_val, sum[i]);
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = block_row + ty + i * kBlockRows;
        c[static_cast<std::size_t>(row) * n + col] = sum[i];
    }
}

template <int TILE>
__global__ void BlockGemmKernelSmall(const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ c,
                                     int n) {
    __shared__ float tile_a[TILE][TILE + 1];
    __shared__ float tile_b[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    tile_a[ty][tx] = a[ty * n + tx];
    tile_b[ty][tx] = b[ty * n + tx];
    __syncthreads();

    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < TILE; ++k) {
        sum = fmaf(tile_a[ty][k], tile_b[k][tx], sum);
    }

    c[ty * n + tx] = sum;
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

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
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

    if (n >= kTileSize) {
        const dim3 block(kTileSize, kBlockRows);
        const dim3 grid(n / kTileSize, n / kTileSize);
        BlockGemmKernel32<<<grid, block, 0, 0>>>(d_a, d_b, d_c, n);
    } else if (n == 16) {
        BlockGemmKernelSmall<16><<<1, dim3(16, 16), 0, 0>>>(d_a, d_b, d_c, n);
    } else if (n == 8) {
        BlockGemmKernelSmall<8><<<1, dim3(8, 8), 0, 0>>>(d_a, d_b, d_c, n);
    } else if (n == 4) {
        BlockGemmKernelSmall<4><<<1, dim3(4, 4), 0, 0>>>(d_a, d_b, d_c, n);
    } else if (n == 2) {
        BlockGemmKernelSmall<2><<<1, dim3(2, 2), 0, 0>>>(d_a, d_b, d_c, n);
    } else {
        BlockGemmKernelSmall<1><<<1, dim3(1, 1), 0, 0>>>(d_a, d_b, d_c, n);
    }

    std::vector<float> c(elements);

    cudaMemcpy(c.data(), d_c, matrix_bytes, cudaMemcpyDeviceToHost);

    return c;
}

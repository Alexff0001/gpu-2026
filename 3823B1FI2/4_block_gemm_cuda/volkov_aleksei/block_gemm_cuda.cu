#include "block_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <thread>

namespace {

__global__ void BlockGemmSmallKernel(const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ c,
                                     int n) {
    __shared__ float tile_a[16][16];
    __shared__ float tile_b[16][16];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * 16 + ty;
    int col = blockIdx.x * 16 + tx;

    float sum = 0.0f;
    for (int kb = 0; kb < n; kb += 16) {
        tile_a[ty][tx] = (row < n && kb + tx < n) ? a[row * n + kb + tx] : 0.0f;
        tile_b[ty][tx] = (kb + ty < n && col < n) ? b[(kb + ty) * n + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum += tile_a[ty][k] * tile_b[k][tx];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

__global__ void BlockGemmKernel(const float4* __restrict__ a,
                                const float4* __restrict__ b,
                                float4* __restrict__ c,
                                int n) {
    __shared__ float tile_a[64][17];
    __shared__ float4 tile_b[16][16];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int a_row = tid >> 2;
    int a_col4 = tid & 3;
    int b_row = tid >> 4;
    int b_col4 = tid & 15;

    int block_row = blockIdx.y * 64;
    int block_col4 = blockIdx.x * 16;
    int n4 = n >> 2;

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int kb4 = 0; kb4 < n4; kb4 += 4) {
        float4 av = a[(block_row + a_row) * n4 + kb4 + a_col4];
        int a_col = a_col4 << 2;
        tile_a[a_row][a_col + 0] = av.x;
        tile_a[a_row][a_col + 1] = av.y;
        tile_a[a_row][a_col + 2] = av.z;
        tile_a[a_row][a_col + 3] = av.w;

        tile_b[b_row][b_col4] = b[((kb4 << 2) + b_row) * n4 + block_col4 + b_col4];

        __syncthreads();

        int r = ty << 2;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float4 bv = tile_b[k][tx];
            float a0 = tile_a[r + 0][k];
            float a1 = tile_a[r + 1][k];
            float a2 = tile_a[r + 2][k];
            float a3 = tile_a[r + 3][k];

            acc0.x += a0 * bv.x;
            acc0.y += a0 * bv.y;
            acc0.z += a0 * bv.z;
            acc0.w += a0 * bv.w;

            acc1.x += a1 * bv.x;
            acc1.y += a1 * bv.y;
            acc1.z += a1 * bv.z;
            acc1.w += a1 * bv.w;

            acc2.x += a2 * bv.x;
            acc2.y += a2 * bv.y;
            acc2.z += a2 * bv.z;
            acc2.w += a2 * bv.w;

            acc3.x += a3 * bv.x;
            acc3.y += a3 * bv.y;
            acc3.z += a3 * bv.z;
            acc3.w += a3 * bv.w;
        }

        __syncthreads();
    }

    int out_row = block_row + (ty << 2);
    int out_col4 = block_col4 + tx;
    c[(out_row + 0) * n4 + out_col4] = acc0;
    c[(out_row + 1) * n4 + out_col4] = acc1;
    c[(out_row + 2) * n4 + out_col4] = acc2;
    c[(out_row + 3) * n4 + out_col4] = acc3;
}

struct DeviceBuffer {
    float* ptr = nullptr;
    size_t capacity = 0;

    float* Get(size_t count) {
        if (count > capacity) {
            if (ptr != nullptr) {
                cudaFree(ptr);
            }
            cudaMalloc(&ptr, count * sizeof(float));
            capacity = count;
        }
        return ptr;
    }

    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
};

DeviceBuffer g_device_mem;

}

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }

    size_t num_elements = static_cast<size_t>(n) * n;
    size_t bytes = num_elements * sizeof(float);

    float* d_mem = g_device_mem.Get(3 * num_elements);
    float* d_a = d_mem;
    float* d_b = d_mem + num_elements;
    float* d_c = d_mem + 2 * num_elements;

    std::vector<float> c;
    std::thread alloc_thread([&c, num_elements] { c.resize(num_elements); });

    cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    if (n >= 64 && (n % 64 == 0)) {
        dim3 grid(n / 64, n / 64);
        BlockGemmKernel<<<grid, block>>>(reinterpret_cast<const float4*>(d_a),
                                         reinterpret_cast<const float4*>(d_b),
                                         reinterpret_cast<float4*>(d_c),
                                         n);
    } else {
        dim3 grid((n + 15) / 16, (n + 15) / 16);
        BlockGemmSmallKernel<<<grid, block>>>(d_a, d_b, d_c, n);
    }

    alloc_thread.join();

    cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost);

    return c;
}

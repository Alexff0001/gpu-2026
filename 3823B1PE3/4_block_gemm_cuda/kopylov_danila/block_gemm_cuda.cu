#include "block_gemm_cuda.h"

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include <thread>

namespace {

constexpr int SMALL_TILE = 16;

__global__ void BlockGemmSmallKernel(const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ c,
                                     int n) {
    __shared__ float As[SMALL_TILE][SMALL_TILE + 1];
    __shared__ float Bs[SMALL_TILE][SMALL_TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * SMALL_TILE + ty;
    const int col = blockIdx.x * SMALL_TILE + tx;

    float sum = 0.0f;
    for (int t = 0; t < n; t += SMALL_TILE) {
        As[ty][tx] = (row < n && t + tx < n) ? a[row * n + t + tx] : 0.0f;
        Bs[ty][tx] = (t + ty < n && col < n) ? b[(t + ty) * n + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < SMALL_TILE; ++k) {
            sum = fmaf(As[ty][k], Bs[k][tx], sum);
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

__global__ void BlockGemmFastKernel(const float* __restrict__ a,
                                    const float* __restrict__ b,
                                    float* __restrict__ c,
                                    int n) {
    __shared__ float As[8][128];
    __shared__ float Bs[8][128];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int block_row = blockIdx.y * 128;
    const int block_col = blockIdx.x * 128;

    const int a_row = tid >> 1;
    const int a_col = (tid & 1) << 2;
    const int b_row = tid >> 5;
    const int b_col = (tid & 31) << 2;

    float acc[8][8] = {{0.0f}};
    float reg_a[8];
    float reg_b[8];

    for (int k = 0; k < n; k += 8) {
        const float4 a4 = reinterpret_cast<const float4*>(
            &a[(block_row + a_row) * n + k + a_col])[0];
        As[a_col + 0][a_row] = a4.x;
        As[a_col + 1][a_row] = a4.y;
        As[a_col + 2][a_row] = a4.z;
        As[a_col + 3][a_row] = a4.w;

        const float4 b4 = reinterpret_cast<const float4*>(
            &b[(k + b_row) * n + block_col + b_col])[0];
        reinterpret_cast<float4*>(&Bs[b_row][b_col])[0] = b4;

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                reg_a[m] = As[kk][ty * 8 + m];
            }
            const float4 b_lo = reinterpret_cast<const float4*>(&Bs[kk][tx * 4])[0];
            const float4 b_hi = reinterpret_cast<const float4*>(&Bs[kk][tx * 4 + 64])[0];
            reg_b[0] = b_lo.x;
            reg_b[1] = b_lo.y;
            reg_b[2] = b_lo.z;
            reg_b[3] = b_lo.w;
            reg_b[4] = b_hi.x;
            reg_b[5] = b_hi.y;
            reg_b[6] = b_hi.z;
            reg_b[7] = b_hi.w;

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[m][j] = fmaf(reg_a[m], reg_b[j], acc[m][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int c_row = block_row + ty * 8 + m;
        reinterpret_cast<float4*>(&c[c_row * n + block_col + tx * 4])[0] =
            make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        reinterpret_cast<float4*>(&c[c_row * n + block_col + tx * 4 + 64])[0] =
            make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
    }
}

struct BlockGemmState {
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;

    void Ensure(size_t total) {
        if (stream == nullptr) {
            cudaStreamCreate(&stream);
        }
        if (total > capacity) {
            if (d_a != nullptr) cudaFree(d_a);
            if (d_b != nullptr) cudaFree(d_b);
            if (d_c != nullptr) cudaFree(d_c);
            const size_t bytes = total * sizeof(float);
            cudaMalloc(&d_a, bytes);
            cudaMalloc(&d_b, bytes);
            cudaMalloc(&d_c, bytes);
            capacity = total;
        }
    }
};

}

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }

    static BlockGemmState state;
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t bytes = total * sizeof(float);
    state.Ensure(total);

    std::vector<float> result;
    if (n >= 512) {
        std::thread alloc_thread([&]() { result.resize(total); });
        cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        const dim3 block(16, 16);
        const dim3 grid(n / 128, n / 128);
        BlockGemmFastKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);
        alloc_thread.join();
    } else {
        cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        if (n >= 128) {
            const dim3 block(16, 16);
            const dim3 grid(n / 128, n / 128);
            BlockGemmFastKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);
        } else {
            const dim3 block(SMALL_TILE, SMALL_TILE);
            const dim3 grid((n + SMALL_TILE - 1) / SMALL_TILE, (n + SMALL_TILE - 1) / SMALL_TILE);
            BlockGemmSmallKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);
        }
        result.resize(total);
    }

    cudaMemcpyAsync(result.data(), state.d_c, bytes, cudaMemcpyDeviceToHost, state.stream);
    cudaStreamSynchronize(state.stream);

    return result;
}

#include "naive_gemm_cuda.h"

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include <thread>

namespace {

__global__ void NaiveGemmSmallKernel(const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ c,
                                     int n) {
    const int col = blockIdx.x * 16 + threadIdx.x;
    const int row = blockIdx.y * 16 + threadIdx.y;
    if (row >= n || col >= n) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[row * n + k], b[k * n + col], sum);
    }
    c[row * n + col] = sum;
}

__global__ void NaiveGemmFastKernel(const float* __restrict__ a,
                                    const float* __restrict__ b,
                                    float* __restrict__ c,
                                    int n) {
    const int row_base = (blockIdx.y * 8 + threadIdx.y) * 8;
    const int col_base = (blockIdx.x * 32 + threadIdx.x) * 4;

    float acc[8][4] = {{0.0f}};

    for (int k = 0; k < n; k += 4) {
        const float4 b0 = reinterpret_cast<const float4*>(&b[(k + 0) * n + col_base])[0];
        const float4 b1 = reinterpret_cast<const float4*>(&b[(k + 1) * n + col_base])[0];
        const float4 b2 = reinterpret_cast<const float4*>(&b[(k + 2) * n + col_base])[0];
        const float4 b3 = reinterpret_cast<const float4*>(&b[(k + 3) * n + col_base])[0];

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 av = reinterpret_cast<const float4*>(&a[(row_base + r) * n + k])[0];
            acc[r][0] = fmaf(av.x, b0.x, acc[r][0]);
            acc[r][1] = fmaf(av.x, b0.y, acc[r][1]);
            acc[r][2] = fmaf(av.x, b0.z, acc[r][2]);
            acc[r][3] = fmaf(av.x, b0.w, acc[r][3]);

            acc[r][0] = fmaf(av.y, b1.x, acc[r][0]);
            acc[r][1] = fmaf(av.y, b1.y, acc[r][1]);
            acc[r][2] = fmaf(av.y, b1.z, acc[r][2]);
            acc[r][3] = fmaf(av.y, b1.w, acc[r][3]);

            acc[r][0] = fmaf(av.z, b2.x, acc[r][0]);
            acc[r][1] = fmaf(av.z, b2.y, acc[r][1]);
            acc[r][2] = fmaf(av.z, b2.z, acc[r][2]);
            acc[r][3] = fmaf(av.z, b2.w, acc[r][3]);

            acc[r][0] = fmaf(av.w, b3.x, acc[r][0]);
            acc[r][1] = fmaf(av.w, b3.y, acc[r][1]);
            acc[r][2] = fmaf(av.w, b3.z, acc[r][2]);
            acc[r][3] = fmaf(av.w, b3.w, acc[r][3]);
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 out_v = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
        reinterpret_cast<float4*>(&c[(row_base + r) * n + col_base])[0] = out_v;
    }
}

struct GemmCudaState {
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

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }

    static GemmCudaState state;
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t bytes = total * sizeof(float);
    state.Ensure(total);

    std::vector<float> result;
    if (n >= 512) {
        std::thread alloc_thread([&]() { result.resize(total); });
        cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        const dim3 block(32, 8);
        const dim3 grid(n / 128, n / 64);
        NaiveGemmFastKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);
        alloc_thread.join();
    } else {
        cudaMemcpyAsync(state.d_a, a.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        cudaMemcpyAsync(state.d_b, b.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        if (n >= 128) {
            const dim3 block(32, 8);
            const dim3 grid(n / 128, n / 64);
            NaiveGemmFastKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);
        } else {
            const dim3 block(16, 16);
            const dim3 grid((n + 15) / 16, (n + 15) / 16);
            NaiveGemmSmallKernel<<<grid, block, 0, state.stream>>>(state.d_a, state.d_b, state.d_c, n);
        }
        result.resize(total);
    }

    cudaMemcpyAsync(result.data(), state.d_c, bytes, cudaMemcpyDeviceToHost, state.stream);
    cudaStreamSynchronize(state.stream);

    return result;
}

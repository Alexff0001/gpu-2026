#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

namespace {

// Running (max, sum of exp(x - max)) pair: lets us find the row maximum and
// the denominator in a single pass over the input ("online softmax").
struct MaxSum {
    float m;
    float s;
};

__device__ __forceinline__ MaxSum Combine(MaxSum a, MaxSum b) {
    if (a.m == -CUDART_INF_F) return b;
    if (b.m == -CUDART_INF_F) return a;
    if (a.m >= b.m) {
        return {a.m, a.s + b.s * __expf(b.m - a.m)};
    }
    return {b.m, b.s + a.s * __expf(a.m - b.m)};
}

__device__ __forceinline__ MaxSum WarpReduce(MaxSum v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        MaxSum o;
        o.m = __shfl_xor_sync(0xffffffff, v.m, offset);
        o.s = __shfl_xor_sync(0xffffffff, v.s, offset);
        v = Combine(v, o);
    }
    return v;
}

// One CUDA block processes one row.
__global__ void SoftmaxKernel(const float* __restrict__ in,
                              float* __restrict__ out, int row_size) {
    __shared__ MaxSum warp_vals[32];
    __shared__ MaxSum row_val;

    const size_t base = (size_t)blockIdx.x * row_size;
    const float* row_in = in + base;
    float* row_out = out + base;

    // Pass 1: per-thread online max/sum.
    MaxSum v = {-CUDART_INF_F, 0.0f};
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        const float x = row_in[i];
        if (x > v.m) {
            v.s = (v.m == -CUDART_INF_F ? 0.0f : v.s * __expf(v.m - x)) + 1.0f;
            v.m = x;
        } else {
            v.s += __expf(x - v.m);
        }
    }

    // Block reduction: warp shuffles, then shared memory across warps.
    v = WarpReduce(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_vals[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int warps = (blockDim.x + 31) >> 5;
        v = lane < warps ? warp_vals[lane] : MaxSum{-CUDART_INF_F, 0.0f};
        v = WarpReduce(v);
        if (lane == 0) row_val = v;
    }
    __syncthreads();

    const float row_max = row_val.m;
    const float inv_sum = 1.0f / row_val.s;

    // Pass 2: write normalized exponents.
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        row_out[i] = __expf(row_in[i] - row_max) * inv_sum;
    }
}

struct DeviceBuffers {
    float *in = nullptr, *out = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;

    void Reserve(size_t n) {
        if (!stream) cudaStreamCreate(&stream);
        if (n <= capacity) return;
        if (in) cudaFree(in);
        if (out) cudaFree(out);
        cudaMalloc(&in, n * sizeof(float));
        cudaMalloc(&out, n * sizeof(float));
        capacity = n;
    }
};

DeviceBuffers g_buf;

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    const size_t n = input.size();
    if (n == 0 || row_count <= 0) return std::vector<float>(n);
    const int row_size = static_cast<int>(n / row_count);
    g_buf.Reserve(n);

    cudaMemcpyAsync(g_buf.in, input.data(), n * sizeof(float),
                    cudaMemcpyHostToDevice, g_buf.stream);

    // Must be a multiple of 32: __shfl_xor_sync needs full warps.
    int threads = 256;
    if (row_size < threads) threads = row_size < 32 ? 32 : row_size / 32 * 32;
    if (row_size >= 8192) threads = 1024;
    else if (row_size >= 2048) threads = 512;

    SoftmaxKernel<<<row_count, threads, 0, g_buf.stream>>>(g_buf.in,
                                                           g_buf.out,
                                                           row_size);

    // Host allocation overlaps with the kernel.
    std::vector<float> output(n);

    cudaMemcpyAsync(output.data(), g_buf.out, n * sizeof(float),
                    cudaMemcpyDeviceToHost, g_buf.stream);
    cudaStreamSynchronize(g_buf.stream);
    return output;
}

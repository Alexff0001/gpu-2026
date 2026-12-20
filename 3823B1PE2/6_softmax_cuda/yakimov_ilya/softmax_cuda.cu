#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <thread>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error '%s' at %s:%d\n",                \
                         cudaGetErrorString(err_), __FILE__, __LINE__);       \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

#define FULL_MASK 0xffffffffu

__device__ __forceinline__ float BlockReduceMax(float v, float* red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = (lane < (blockDim.x >> 5)) ? red[lane] : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
    __syncthreads();
    return v;
}

__device__ __forceinline__ float BlockReduceSum(float v, float* red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = (lane < (blockDim.x >> 5)) ? red[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    __syncthreads();
    return v;
}

template <int ITEMS>
__global__ void __launch_bounds__(1024) SoftmaxRegKernel(float4* __restrict__ data, int vec_per_row) {
    __shared__ float red[32];

    float4* row = data + static_cast<size_t>(blockIdx.x) * vec_per_row;
    float4 v[ITEMS];

    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int idx = threadIdx.x + i * blockDim.x;
        v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (idx < vec_per_row) {
            v[i] = row[idx];
            m = fmaxf(m, fmaxf(fmaxf(v[i].x, v[i].y), fmaxf(v[i].z, v[i].w)));
        }
    }
    m = BlockReduceMax(m, red);

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int idx = threadIdx.x + i * blockDim.x;
        if (idx < vec_per_row) {
            v[i].x = expf(v[i].x - m);
            v[i].y = expf(v[i].y - m);
            v[i].z = expf(v[i].z - m);
            v[i].w = expf(v[i].w - m);
            sum += (v[i].x + v[i].y) + (v[i].z + v[i].w);
        }
    }
    sum = BlockReduceSum(sum, red);
    const float inv = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int idx = threadIdx.x + i * blockDim.x;
        if (idx < vec_per_row) {
            v[i].x *= inv;
            v[i].y *= inv;
            v[i].z *= inv;
            v[i].w *= inv;
            row[idx] = v[i];
        }
    }
}

__global__ void __launch_bounds__(1024) SoftmaxGenericKernel(float* __restrict__ data, int row_size) {
    __shared__ float red[32];
    float* row = data + static_cast<size_t>(blockIdx.x) * row_size;

    float m = -INFINITY;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) m = fmaxf(m, row[i]);
    m = BlockReduceMax(m, red);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) sum += expf(row[i] - m);
    sum = BlockReduceSum(sum, red);
    const float inv = 1.0f / sum;

    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        row[i] = expf(row[i] - m) * inv;
    }
}

namespace {

struct DeviceCache {
    float* ptr = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;
};

DeviceCache& Cache() {
    static DeviceCache cache;
    return cache;
}

void EnsureCapacity(DeviceCache& c, size_t n) {
    if (c.stream == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
    }
    if (c.capacity < n) {
        if (c.ptr) CUDA_CHECK(cudaFree(c.ptr));
        CUDA_CHECK(cudaMalloc(&c.ptr, n * sizeof(float)));
        c.capacity = n;
    }
}

template <int ITEMS>
void LaunchReg(float* d_ptr, int rows, int vec_per_row, int threads, cudaStream_t s) {
    SoftmaxRegKernel<ITEMS><<<rows, threads, 0, s>>>(
        reinterpret_cast<float4*>(d_ptr), vec_per_row);
}

void LaunchSoftmax(float* d_ptr, int rows, int row_size, cudaStream_t s) {
    if (row_size % 4 == 0) {
        const int vec = row_size / 4;
        const int threads = std::min(1024, std::max(32, (vec + 31) / 32 * 32));
        const int items = (vec + threads - 1) / threads;
        if (items <= 1)       LaunchReg<1>(d_ptr, rows, vec, threads, s);
        else if (items <= 2)  LaunchReg<2>(d_ptr, rows, vec, threads, s);
        else if (items <= 4)  LaunchReg<4>(d_ptr, rows, vec, threads, s);
        else if (items <= 8)  LaunchReg<8>(d_ptr, rows, vec, threads, s);
        else SoftmaxGenericKernel<<<rows, 1024, 0, s>>>(d_ptr, row_size);
    } else {
        SoftmaxGenericKernel<<<rows, 256, 0, s>>>(d_ptr, row_size);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    std::vector<float> output;
    const size_t n = input.size();
    if (n == 0 || row_count <= 0) return output;
    const int row_size = static_cast<int>(n / static_cast<size_t>(row_count));
    if (row_size <= 0) return std::vector<float>(n);

    DeviceCache& cache = Cache();
    EnsureCapacity(cache, n);
    float* d_buf = cache.ptr;
    cudaStream_t stream = cache.stream;

    std::thread allocator([&output, n]() { output.resize(n); });

    const size_t kChunkElems = size_t(1) << 23;
    const int rows_per_chunk =
        static_cast<int>(std::max<size_t>(1, kChunkElems / static_cast<size_t>(row_size)));
    const float* h_in = input.data();

    for (int r = 0; r < row_count; r += rows_per_chunk) {
        const int rows = std::min(rows_per_chunk, row_count - r);
        const size_t off = static_cast<size_t>(r) * row_size;
        const size_t cnt = static_cast<size_t>(rows) * row_size;
        CUDA_CHECK(cudaMemcpyAsync(d_buf + off, h_in + off, cnt * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        LaunchSoftmax(d_buf + off, rows, row_size, stream);
    }

    allocator.join();
    float* h_out = output.data();

    for (int r = 0; r < row_count; r += rows_per_chunk) {
        const int rows = std::min(rows_per_chunk, row_count - r);
        const size_t off = static_cast<size_t>(r) * row_size;
        const size_t cnt = static_cast<size_t>(rows) * row_size;
        CUDA_CHECK(cudaMemcpyAsync(h_out + off, d_buf + off, cnt * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return output;
}

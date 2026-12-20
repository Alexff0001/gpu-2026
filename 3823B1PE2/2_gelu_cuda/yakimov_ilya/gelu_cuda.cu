#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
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

__device__ __forceinline__ float GeluValue(float x) {
    const float u = 0.7978845608028654f * fmaf(0.044715f * x * x, x, x);
    return x / (1.0f + expf(-2.0f * u));
}

__global__ void GeluKernel4(float4* __restrict__ data, size_t vec_count) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vec_count; i += stride) {
        float4 v = data[i];
        v.x = GeluValue(v.x);
        v.y = GeluValue(v.y);
        v.z = GeluValue(v.z);
        v.w = GeluValue(v.w);
        data[i] = v;
    }
}

__global__ void GeluKernel1(float* __restrict__ data, size_t count) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        data[i] = GeluValue(data[i]);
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

void LaunchGelu(float* d_ptr, size_t count, cudaStream_t stream) {
    const size_t vec_count = count / 4;
    if (vec_count > 0) {
        const int block = 256;
        size_t blocks = (vec_count + block - 1) / block;
        blocks = std::min<size_t>(blocks, 1u << 20);
        GeluKernel4<<<static_cast<unsigned>(blocks), block, 0, stream>>>(
            reinterpret_cast<float4*>(d_ptr), vec_count);
    }
    const size_t tail = count - vec_count * 4;
    if (tail > 0) {
        GeluKernel1<<<1, 32, 0, stream>>>(d_ptr + vec_count * 4, tail);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const size_t n = input.size();
    std::vector<float> output;
    if (n == 0) return output;

    DeviceCache& cache = Cache();
    EnsureCapacity(cache, n);
    float* d_buf = cache.ptr;
    cudaStream_t stream = cache.stream;

    std::thread allocator([&output, n]() { output.resize(n); });

    const size_t kChunk = size_t(1) << 23;
    const float* h_in = input.data();

    for (size_t off = 0; off < n; off += kChunk) {
        const size_t cnt = std::min(kChunk, n - off);
        CUDA_CHECK(cudaMemcpyAsync(d_buf + off, h_in + off, cnt * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        LaunchGelu(d_buf + off, cnt, stream);
    }

    allocator.join();
    float* h_out = output.data();

    for (size_t off = 0; off < n; off += kChunk) {
        const size_t cnt = std::min(kChunk, n - off);
        CUDA_CHECK(cudaMemcpyAsync(h_out + off, d_buf + off, cnt * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return output;
}

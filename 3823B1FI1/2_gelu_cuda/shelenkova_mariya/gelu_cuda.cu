#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            throw std::runtime_error(std::string("CUDA error: ") +              \
                                     cudaGetErrorString(err_));                 \
        }                                                                       \
    } while (0)

namespace {
constexpr float kK0 = -2.0f * 0.7978845608028654f;
constexpr float kK1 = kK0 * 0.044715f;

__device__ __forceinline__ float GeluValue(float x) {
    const float t = x * (kK0 + kK1 * x * x);
    return x / (1.0f + __expf(t));
}

__global__ void GeluKernel4(float4* data, size_t count4) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count4; i += stride) {
        float4 v = data[i];
        v.x = GeluValue(v.x);
        v.y = GeluValue(v.y);
        v.z = GeluValue(v.z);
        v.w = GeluValue(v.w);
        data[i] = v;
    }
}

__global__ void GeluKernelTail(float* data, size_t offset, size_t count) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        data[offset + i] = GeluValue(data[offset + i]);
    }
}

constexpr int kStreams = 4;

struct GpuContext {
    float* d_buf = nullptr;
    size_t capacity = 0;
    cudaStream_t streams[kStreams];
    bool streams_ready = false;

    void EnsureStreams() {
        if (streams_ready) return;
        for (int i = 0; i < kStreams; ++i) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        }
        streams_ready = true;
    }

    void EnsureCapacity(size_t n) {
        if (n <= capacity) return;
        if (d_buf != nullptr) {
            CUDA_CHECK(cudaFree(d_buf));
            d_buf = nullptr;
            capacity = 0;
        }
        CUDA_CHECK(cudaMalloc(&d_buf, n * sizeof(float)));
        capacity = n;
    }

    ~GpuContext() {
        if (d_buf) cudaFree(d_buf);
        if (streams_ready) {
            for (int i = 0; i < kStreams; ++i) cudaStreamDestroy(streams[i]);
        }
    }
};

GpuContext& Context() {
    static GpuContext ctx;
    return ctx;
}
}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const size_t n = input.size();
    if (n == 0) {
        return std::vector<float>();
    }

    GpuContext& ctx = Context();
    ctx.EnsureStreams();
    ctx.EnsureCapacity(n);

    const int num_chunks = (n >= (1u << 20)) ? kStreams : 1;

    size_t chunk = (n + num_chunks - 1) / num_chunks;
    chunk = (chunk + 3) / 4 * 4;

    const float* src = input.data();
    float* d_buf = ctx.d_buf;

    const int threads = 256;

    size_t offsets[kStreams];
    size_t counts[kStreams];
    for (int c = 0; c < num_chunks; ++c) {
        const size_t begin = static_cast<size_t>(c) * chunk;
        const size_t cnt = (begin >= n) ? 0 : ((begin + chunk > n) ? (n - begin) : chunk);
        offsets[c] = begin;
        counts[c] = cnt;
        if (cnt == 0) continue;

        cudaStream_t s = ctx.streams[c];
        CUDA_CHECK(cudaMemcpyAsync(d_buf + begin, src + begin, cnt * sizeof(float),
                                   cudaMemcpyHostToDevice, s));

        const size_t cnt4 = cnt / 4;
        if (cnt4 > 0) {
            size_t blocks = (cnt4 + threads - 1) / threads;
            if (blocks > 65535 * 4) blocks = 65535 * 4;
            GeluKernel4<<<static_cast<unsigned>(blocks), threads, 0, s>>>(
                reinterpret_cast<float4*>(d_buf + begin), cnt4);
            CUDA_CHECK(cudaGetLastError());
        }
        const size_t tail = cnt - cnt4 * 4;
        if (tail > 0) {
            GeluKernelTail<<<1, 32, 0, s>>>(d_buf + begin, cnt4 * 4, tail);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    std::vector<float> result(n);

    for (int c = 0; c < num_chunks; ++c) {
        if (counts[c] == 0) continue;
        CUDA_CHECK(cudaMemcpyAsync(result.data() + offsets[c], d_buf + offsets[c],
                                   counts[c] * sizeof(float), cudaMemcpyDeviceToHost,
                                   ctx.streams[c]));
    }

    for (int c = 0; c < num_chunks; ++c) {
        if (counts[c] == 0) continue;
        CUDA_CHECK(cudaStreamSynchronize(ctx.streams[c]));
    }

    return result;
}

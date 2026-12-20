#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <thread>

namespace {

constexpr float kC0 = 1.5957691216057308f;  // 2 * sqrt(2 / pi)
constexpr float kC1 = kC0 * 0.044715f;
constexpr int kThreads = 256;

__device__ __forceinline__ float Gelu(float x) {
    return x / (1.0f + __expf(-x * (kC0 + kC1 * x * x)));
}

__global__ void GeluKernel(const float* __restrict__ in, float* __restrict__ out, int n4) {
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = __ldg(in4 + i);
        float4 r;
        r.x = Gelu(v.x);
        r.y = Gelu(v.y);
        r.z = Gelu(v.z);
        r.w = Gelu(v.w);
        out4[i] = r;
    }
}

__global__ void GeluTailKernel(const float* __restrict__ in, float* __restrict__ out, int n,
                               int offset) {
    const int i = offset + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = Gelu(in[i]);
    }
}

struct DeviceCache {
    float* d_in = nullptr;
    float* d_out = nullptr;
    cudaStream_t stream = nullptr;
    std::size_t capacity = 0;
};

DeviceCache& Cache() {
    static DeviceCache cache;
    return cache;
}

void Ensure(std::size_t n) {
    DeviceCache& cache = Cache();
    if (cache.stream == nullptr) {
        cudaStreamCreateWithFlags(&cache.stream, cudaStreamNonBlocking);
    }
    if (n <= cache.capacity) {
        return;
    }
    if (cache.d_in != nullptr) {
        cudaFree(cache.d_in);
        cudaFree(cache.d_out);
    }
    const std::size_t bytes = n * sizeof(float);
    cudaMalloc(&cache.d_in, bytes);
    cudaMalloc(&cache.d_out, bytes);
    cache.capacity = n;
}

}  // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const int n = static_cast<int>(input.size());
    if (n == 0) {
        return {};
    }

    Ensure(static_cast<std::size_t>(n));
    DeviceCache& cache = Cache();
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);

    std::vector<float> output;
    std::thread preparer([&]() { output.resize(static_cast<std::size_t>(n)); });

    cudaMemcpyAsync(cache.d_in, input.data(), bytes, cudaMemcpyHostToDevice, cache.stream);

    const int n4 = n >> 2;
    if (n4 > 0) {
        int blocks = (n4 + kThreads - 1) / kThreads;
        if (blocks > 1024) {
            blocks = 1024;
        }
        GeluKernel<<<blocks, kThreads, 0, cache.stream>>>(cache.d_in, cache.d_out, n4);
    }
    if ((n & 3) != 0) {
        const int offset = n4 << 2;
        GeluTailKernel<<<1, 4, 0, cache.stream>>>(cache.d_in, cache.d_out, n, offset);
    }

    preparer.join();
    cudaMemcpyAsync(output.data(), cache.d_out, bytes, cudaMemcpyDeviceToHost, cache.stream);
    cudaStreamSynchronize(cache.stream);
    return output;
}

#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {

constexpr float kC0 = 1.5957691216057308f;
constexpr float kC1 = kC0 * 0.044715f;
constexpr int kThreads = 256;

void Check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

__device__ __forceinline__ float GeluValue(float x) {
    const float u = x * (kC0 + kC1 * x * x);
    return x / (1.0f + __expf(-u));
}

__global__ void GeluKernel(float* data, std::size_t n) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) {
        data[i] = GeluValue(data[i]);
    }
}

__global__ void GeluVecKernel(float4* data, std::size_t vec_n) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < vec_n) {
        float4 x = data[i];
        x.x = GeluValue(x.x);
        x.y = GeluValue(x.y);
        x.z = GeluValue(x.z);
        x.w = GeluValue(x.w);
        data[i] = x;
    }
}

float* DeviceBuffer(std::size_t n) {
    static float* buffer = nullptr;
    static std::size_t capacity = 0;
    if (n > capacity) {
        if (buffer != nullptr) {
            Check(cudaFree(buffer));
        }
        Check(cudaMalloc(reinterpret_cast<void**>(&buffer), n * sizeof(float)));
        capacity = n;
    }
    return buffer;
}

}  // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const std::size_t n = input.size();
    if (n == 0) {
        return {};
    }

    const std::size_t bytes = n * sizeof(float);
    float* d_data = DeviceBuffer(n);

    std::vector<float> output;
    output.reserve(n);
    std::thread preparer([&output, n]() { output.resize(n); });

    Check(cudaMemcpy(d_data, input.data(), bytes, cudaMemcpyHostToDevice));

    if ((n & 3u) == 0u && (reinterpret_cast<std::uintptr_t>(d_data) & 15u) == 0u) {
        const std::size_t vec_n = n / 4;
        const unsigned blocks = static_cast<unsigned>((vec_n + kThreads - 1) / kThreads);
        GeluVecKernel<<<blocks, kThreads>>>(reinterpret_cast<float4*>(d_data), vec_n);
    } else {
        const unsigned blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
        GeluKernel<<<blocks, kThreads>>>(d_data, n);
    }
    Check(cudaGetLastError());

    preparer.join();
    Check(cudaMemcpy(output.data(), d_data, bytes, cudaMemcpyDeviceToHost));

    return output;
}

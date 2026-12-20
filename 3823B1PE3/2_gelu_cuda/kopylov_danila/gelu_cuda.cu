#include "gelu_cuda.h"

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include <thread>

namespace {

__device__ __forceinline__ float GeluDevice(float x) {
    const float z = x * (-1.59576912f - 0.071354816f * x * x);
    if (z > 88.0f) return 0.0f;
    if (z < -88.0f) return x;
    return x / (1.0f + expf(z));
}

__global__ void GeluKernel(float4* data4, float* data, size_t n4, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 v = data4[idx];
        v.x = GeluDevice(v.x);
        v.y = GeluDevice(v.y);
        v.z = GeluDevice(v.z);
        v.w = GeluDevice(v.w);
        data4[idx] = v;
    }
    if (idx == 0) {
        for (size_t i = n4 * 4; i < n; ++i) {
            data[i] = GeluDevice(data[i]);
        }
    }
}

struct CudaBufferState {
    float* d_buf = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;

    void Ensure(size_t n) {
        if (stream == nullptr) {
            cudaStreamCreate(&stream);
        }
        if (n > capacity) {
            if (d_buf != nullptr) {
                cudaFree(d_buf);
            }
            cudaMalloc(&d_buf, n * sizeof(float));
            capacity = n;
        }
    }
};

}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) {
        return {};
    }

    static CudaBufferState state;
    const size_t n = input.size();
    const size_t bytes = n * sizeof(float);
    state.Ensure(n);

    const size_t n4 = n / 4;
    const int threads = 256;
    int blocks = static_cast<int>((n4 + threads - 1) / threads);
    if (blocks == 0) {
        blocks = 1;
    }

    std::vector<float> result;
    if (n >= 65536) {
        std::thread alloc_thread([&]() { result.resize(n); });
        cudaMemcpyAsync(state.d_buf, input.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        GeluKernel<<<blocks, threads, 0, state.stream>>>(
            reinterpret_cast<float4*>(state.d_buf), state.d_buf, n4, n);
        alloc_thread.join();
    } else {
        cudaMemcpyAsync(state.d_buf, input.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        GeluKernel<<<blocks, threads, 0, state.stream>>>(
            reinterpret_cast<float4*>(state.d_buf), state.d_buf, n4, n);
        result.resize(n);
    }

    cudaMemcpyAsync(result.data(), state.d_buf, bytes, cudaMemcpyDeviceToHost, state.stream);
    cudaStreamSynchronize(state.stream);

    return result;
}

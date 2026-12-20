#include "gelu_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace {

__device__ __forceinline__ float EvalGelu(float x) {
    constexpr float kAlpha = -1.5957691216f;
    constexpr float kBeta = 0.044715f;
    const float x2 = x * x;
    const float arg = kAlpha * x * (1.0f + kBeta * x2);
    return x / (1.0f + __expf(arg));
}

__global__ void GeluKernelVec4(const float* __restrict__ in,
                               float* __restrict__ out,
                               std::size_t vec4_count,
                               std::size_t total_size) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (idx < vec4_count) {
        const float4 v = reinterpret_cast<const float4*>(in)[idx];
        float4 res;
        res.x = EvalGelu(v.x);
        res.y = EvalGelu(v.y);
        res.z = EvalGelu(v.z);
        res.w = EvalGelu(v.w);
        reinterpret_cast<float4*>(out)[idx] = res;
    }

    const std::size_t tail_start = vec4_count * 4;
    if (idx == 0 && tail_start < total_size) {
        for (std::size_t i = tail_start; i < total_size; ++i) {
            out[i] = EvalGelu(in[i]);
        }
    }
}

class DeviceBuffer {
public:
    float* ptr = nullptr;
    std::size_t capacity_bytes = 0;

    float* Get(std::size_t required_bytes) {
        if (required_bytes > capacity_bytes) {
            if (ptr != nullptr) {
                cudaFree(ptr);
            }
            cudaMalloc(&ptr, required_bytes);
            capacity_bytes = required_bytes;
        }
        return ptr;
    }

    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
};

}  // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const std::size_t size = input.size();
    if (size == 0) {
        return {};
    }

    const std::size_t bytes = size * sizeof(float);

    static DeviceBuffer d_buffer;
    float* d_data = d_buffer.Get(bytes);

    cudaMemcpyAsync(d_data, input.data(), bytes, cudaMemcpyHostToDevice, 0);

    const std::size_t vec4_count = size / 4;
    const std::size_t work_items = (vec4_count > 0) ? vec4_count : 1;
    constexpr int kBlockSize = 256;
    const int grid_size = static_cast<int>((work_items + kBlockSize - 1) / kBlockSize);

    GeluKernelVec4<<<grid_size, kBlockSize, 0, 0>>>(d_data, d_data, vec4_count, size);

    std::vector<float> result(size);

    cudaMemcpy(result.data(), d_data, bytes, cudaMemcpyDeviceToHost);

    return result;
}

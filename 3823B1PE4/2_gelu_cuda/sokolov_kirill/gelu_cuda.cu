#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>

namespace {

void Check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float* data = nullptr;
    std::size_t capacity = 0;
    int device = -1;

    ~DeviceBuffer() {
        if (data) {
            cudaFree(data);
        }
    }

    void Reserve(std::size_t count) {
        int current;
        Check(cudaGetDevice(&current));
        if (device == current && count <= capacity) {
            return;
        }
        if (data) {
            Check(cudaFree(data));
            data = nullptr;
            capacity = 0;
        }
        Check(cudaMalloc(&data, count * sizeof(float)));
        device = current;
        capacity = count;
    }
};

__device__ float Gelu(float x) {
    constexpr float linear = 1.5957691216f;
    const float z = x * fmaf(linear * 0.044715f, x * x, linear);
    const float e = __expf(-fabsf(z));
    return x * __fdividef(x < 0.0f ? e : 1.0f, 1.0f + e);
}

__global__ void GeluKernel(float* data, std::size_t count) {
    const std::size_t i = (std::size_t{blockIdx.x} * blockDim.x + threadIdx.x) * 4;
    if (i + 4 <= count) {
        auto* values = reinterpret_cast<float4*>(data);
        const float4 x = values[i / 4];
        values[i / 4] = make_float4(Gelu(x.x), Gelu(x.y), Gelu(x.z), Gelu(x.w));
    } else {
        for (std::size_t j = i; j < count; ++j) {
            data[j] = Gelu(data[j]);
        }
    }
}

}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const std::size_t count = input.size();
    if (count == 0) {
        return {};
    }

    thread_local DeviceBuffer buffer;
    buffer.Reserve(count);
    const std::size_t bytes = count * sizeof(float);
    Check(cudaMemcpy(buffer.data, input.data(), bytes, cudaMemcpyHostToDevice));

    constexpr unsigned threads = 256;
    const auto blocks = static_cast<unsigned>((count + 4 * threads - 1) / (4 * threads));
    GeluKernel<<<blocks, threads>>>(buffer.data, count);
    Check(cudaGetLastError());

    std::vector<float> output(count);
    Check(cudaMemcpy(output.data(), buffer.data, bytes, cudaMemcpyDeviceToHost));
    return output;
}

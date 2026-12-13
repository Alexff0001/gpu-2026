#include "gelu_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <stdexcept>

static void CheckCUDA(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

static float* GetBuffer(std::size_t count)
{
    static thread_local std::unique_ptr<float, decltype(&cudaFree)> buffer(nullptr, cudaFree);
    static thread_local std::size_t capacity = 0;
    static thread_local int buffer_device = -1;

    int device = 0;
    CheckCUDA(cudaGetDevice(&device));
    if (device != buffer_device || count > capacity)
    {
        buffer.reset();
        capacity = 0;

        float* data = nullptr;
        CheckCUDA(cudaMalloc(&data, count * sizeof(float)));
        buffer.reset(data);
        capacity = count;
        buffer_device = device;
    }

    return buffer.get();
}

static __device__ float Gelu(float num)
{
    constexpr float SQRT_2_DIV_PI = 0.7978845608028654f;
    constexpr float GELU_CONST = 0.044715f;

    float gelu_tanh = tanhf(SQRT_2_DIV_PI * (num + GELU_CONST * num * num * num));

    return (0.5f * num) * (1.0f + gelu_tanh);
}

static __global__ void GeluKernel(float* data, std::size_t count)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t first = i * 4;

    if (first + 3 < count)
    {
        float4* values = reinterpret_cast<float4*>(data);
        float4 value = values[i];
        value.x = Gelu(value.x);
        value.y = Gelu(value.y);
        value.z = Gelu(value.z);
        value.w = Gelu(value.w);
        values[i] = value;
    }
    else if (first < count)
    {
        for (std::size_t j = first; j < count; ++j)
        {
            data[j] = Gelu(data[j]);
        }
    }
}

std::vector<float> GeluCUDA(const std::vector<float>& input)
{
    if (input.empty())
    {
        return {};
    }

    constexpr unsigned int BLOCK_SIZE = 256;
    const std::size_t count = input.size();
    const std::size_t bytes = count * sizeof(float);
    const std::size_t work_items = (count + 3) / 4;
    const unsigned int blocks = static_cast<unsigned int>((work_items + BLOCK_SIZE - 1) / BLOCK_SIZE);
    std::vector<float> res(count);

    float* data = GetBuffer(count);
    CheckCUDA(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));
    GeluKernel<<<blocks, BLOCK_SIZE>>>(data, count);
    CheckCUDA(cudaGetLastError());
    CheckCUDA(cudaMemcpy(res.data(), data, bytes, cudaMemcpyDeviceToHost));

    return res;
}

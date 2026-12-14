#include "gelu_cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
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

namespace
{
constexpr std::size_t CHUNK_SIZE = 4 * 1024 * 1024; // 16 MiB per buffer
constexpr int STREAM_COUNT = 3;

struct Buffer
{
    cudaStream_t stream = nullptr;
    float* data = nullptr;
    float* host = nullptr;

    ~Buffer()
    {
        if (stream)
        {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (data)
        {
            cudaFree(data);
        }
        if (host)
        {
            cudaFreeHost(host);
        }
    }

    void Init()
    {
        CheckCUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CheckCUDA(cudaMalloc(&data, CHUNK_SIZE * sizeof(float)));
        CheckCUDA(cudaMallocHost(&host, CHUNK_SIZE * sizeof(float)));
    }
};

struct Workspace
{
    int device = -1;
    Buffer buffers[STREAM_COUNT];

    explicit Workspace(int index) : device(index)
    {
        for (auto& buffer : buffers)
        {
            buffer.Init();
        }
    }
};

} // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input)
{
    if (input.empty())
    {
        return {};
    }

    constexpr unsigned int BLOCK_SIZE = 256;
    constexpr std::size_t chunk = CHUNK_SIZE;
    if (input.size() <= chunk)
    {
        const std::size_t bytes = input.size() * sizeof(float);
        std::vector<float> res(input.size());
        float* data = nullptr;
        CheckCUDA(cudaMalloc(&data, bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> buffer(data, cudaFree);

        CheckCUDA(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));
        const unsigned int blocks = (input.size() + 4 * BLOCK_SIZE - 1) / (4 * BLOCK_SIZE);
        GeluKernel<<<blocks, BLOCK_SIZE>>>(data, input.size());
        CheckCUDA(cudaGetLastError());
        CheckCUDA(cudaMemcpy(res.data(), data, bytes, cudaMemcpyDeviceToHost));
        return res;
    }

    static thread_local std::unique_ptr<Workspace> workspace;
    int device = 0;
    CheckCUDA(cudaGetDevice(&device));
    if (!workspace || workspace->device != device)
    {
        workspace = std::make_unique<Workspace>(device);
    }

    std::vector<float> res;
    res.reserve(input.size());
    const std::size_t parts = (input.size() + chunk - 1) / chunk;
    try
    {
        // Collect results in order before reusing a stream's pinned buffer.
        for (std::size_t i = 0; i < parts + STREAM_COUNT; ++i)
        {
            Buffer& buffer = workspace->buffers[i % STREAM_COUNT];
            if (i >= STREAM_COUNT)
            {
                CheckCUDA(cudaStreamSynchronize(buffer.stream));
                const std::size_t size = std::min(chunk, input.size() - res.size());
                res.insert(res.end(), buffer.host, buffer.host + size);
            }
            if (i < parts)
            {
                const std::size_t start = i * chunk;
                const std::size_t count = std::min(chunk, input.size() - start);
                const std::size_t bytes = count * sizeof(float);
                std::copy_n(input.data() + start, count, buffer.host);
                CheckCUDA(cudaMemcpyAsync(buffer.data, buffer.host, bytes,
                                          cudaMemcpyHostToDevice, buffer.stream));
                const unsigned int blocks = (count + 4 * BLOCK_SIZE - 1) / (4 * BLOCK_SIZE);
                GeluKernel<<<blocks, BLOCK_SIZE, 0, buffer.stream>>>(buffer.data, count);
                CheckCUDA(cudaGetLastError());
                CheckCUDA(cudaMemcpyAsync(buffer.host, buffer.data, bytes,
                                          cudaMemcpyDeviceToHost, buffer.stream));
            }
        }
    }
    catch (...)
    {
        workspace.reset();
        throw;
    }

    return res;
}

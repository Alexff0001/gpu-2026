#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>

constexpr int BLOCK_SIZE = 256;

static void CheckCUDA(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

static __global__ void SoftmaxKernel(float* data, std::size_t row_size)
{
    __shared__ float maxima[BLOCK_SIZE];
    __shared__ float sums[BLOCK_SIZE];

    const int tid = threadIdx.x;
    float* row = data + static_cast<std::size_t>(blockIdx.x) * row_size;

    float local_max = -CUDART_INF_F;
    for (std::size_t i = tid; i < row_size; i += BLOCK_SIZE)
    {
        local_max = fmaxf(local_max, row[i]);
    }
    maxima[tid] = local_max;
    __syncthreads();

    for (int step = BLOCK_SIZE / 2; step > 0; step /= 2)
    {
        if (tid < step)
        {
            maxima[tid] = fmaxf(maxima[tid], maxima[tid + step]);
        }
        __syncthreads();
    }

    const float row_max = maxima[0];
    float local_sum = 0.0f;
    for (std::size_t i = tid; i < row_size; i += BLOCK_SIZE)
    {
        const float value = expf(row[i] - row_max);
        row[i] = value;
        local_sum += value;
    }
    sums[tid] = local_sum;
    __syncthreads();

    for (int step = BLOCK_SIZE / 2; step > 0; step /= 2)
    {
        if (tid < step)
        {
            sums[tid] += sums[tid + step];
        }
        __syncthreads();
    }

    const float inv_sum = 1.0f / sums[0];
    for (std::size_t i = tid; i < row_size; i += BLOCK_SIZE)
    {
        row[i] *= inv_sum;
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

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count)
{
    if (input.empty())
    {
        return {};
    }

    if (row_count <= 0 || input.size() % row_count != 0)
    {
        throw std::invalid_argument("Input size must be divisible by the number of rows");
    }

    const std::size_t row_size = input.size() / row_count;
    // Never split a row across two kernels.
    if (input.size() <= CHUNK_SIZE || row_size > CHUNK_SIZE)
    {
        const std::size_t bytes = input.size() * sizeof(float);
        std::vector<float> res(input.size());

        float* data = nullptr;
        CheckCUDA(cudaMalloc(&data, bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> buffer(data, cudaFree);

        CheckCUDA(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));
        SoftmaxKernel<<<row_count, BLOCK_SIZE>>>(data, row_size);
        CheckCUDA(cudaGetLastError());
        CheckCUDA(cudaMemcpy(res.data(), data, bytes, cudaMemcpyDeviceToHost));

        return res;
    }

    const std::size_t chunk = CHUNK_SIZE / row_size * row_size;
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
                SoftmaxKernel<<<count / row_size, BLOCK_SIZE, 0, buffer.stream>>>(buffer.data, row_size);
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

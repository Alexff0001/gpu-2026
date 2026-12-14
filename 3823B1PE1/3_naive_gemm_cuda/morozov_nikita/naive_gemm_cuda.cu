#include "naive_gemm_cuda.h"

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

constexpr int ROWS_PER_THREAD = 16;
constexpr int BLOCK_WIDTH = 32;
constexpr int BLOCK_HEIGHT = 4;
constexpr int BLOCK_ROWS = ROWS_PER_THREAD * BLOCK_HEIGHT;
constexpr int BLOCK_COLS = 8 * BLOCK_WIDTH;

static __device__ void Accumulate(float4& sum, float value, float4 right)
{
    sum.x += value * right.x;
    sum.y += value * right.y;
    sum.z += value * right.z;
    sum.w += value * right.w;
}

// A warp reads two groups of adjacent float4 values from each row of B.
static __global__ void NaiveGemmVectorKernel(const float4* __restrict__ a,
                                             const float4* __restrict__ b, float4* c, int stride)
{
    const int row = (blockIdx.y * BLOCK_HEIGHT + threadIdx.y) * ROWS_PER_THREAD;
    const int col = blockIdx.x * (2 * BLOCK_WIDTH) + threadIdx.x;
    float4 sums[ROWS_PER_THREAD][2] = {};

    for (int k = 0; k < stride; ++k)
    {
        const float4* right = b + static_cast<std::size_t>(4 * k) * stride + col;
        #pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i)
        {
            const float4 left = a[static_cast<std::size_t>(row + i) * stride + k];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                const float4* values = right + j * BLOCK_WIDTH;
                Accumulate(sums[i][j], left.x, values[0]);
                Accumulate(sums[i][j], left.y, values[stride]);
                Accumulate(sums[i][j], left.z, values[2 * stride]);
                Accumulate(sums[i][j], left.w, values[3 * stride]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
    {
        float4* output = c + static_cast<std::size_t>(row + i) * stride + col;
        output[0] = sums[i][0];
        output[BLOCK_WIDTH] = sums[i][1];
    }
}

static __global__ void NaiveGemmKernel(const float* a, const float* b, float* c, int n)
{
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n)
    {
        return;
    }

    const std::size_t row_start = static_cast<std::size_t>(row) * n;
    float sum = 0.0f;

    #pragma unroll 4
    for (int k = 0; k < n; ++k)
    {
        sum += a[row_start + k] * b[static_cast<std::size_t>(k) * n + col];
    }

    c[row_start + col] = sum;
}

static void LaunchKernel(const float* d_a, const float* d_b, float* d_c, int n, int rows, cudaStream_t stream)
{
    if (n % BLOCK_COLS == 0 && rows % BLOCK_ROWS == 0)
    {
        const dim3 block(BLOCK_WIDTH, BLOCK_HEIGHT);
        const dim3 grid(n / BLOCK_COLS, rows / BLOCK_ROWS);
        NaiveGemmVectorKernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const float4*>(d_a), reinterpret_cast<const float4*>(d_b),
            reinterpret_cast<float4*>(d_c), n / 4);
    }
    else
    {
        const dim3 block(32, 8);
        const dim3 grid((n + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
        NaiveGemmKernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, n);
    }
    CheckCUDA(cudaGetLastError());
}

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n)
{
    if (n <= 0)
    {
        return {};
    }

    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count)
    {
        throw std::invalid_argument("Matrix size does not match n");
    }

    const std::size_t bytes = count * sizeof(float);

    float* data = nullptr;
    CheckCUDA(cudaMalloc(&data, 3 * bytes));
    const std::unique_ptr<float, decltype(&cudaFree)> buffer(data, cudaFree);
    float* d_a = data;
    float* d_b = data + count;
    float* d_c = data + 2 * count;

    // Each stream processes a separate strip of A and C. All strips share B.
    constexpr int MAX_STREAMS = 8;
    const int stream_count = n >= 2048 && n % (BLOCK_ROWS * MAX_STREAMS) == 0 ? MAX_STREAMS : 1;
    const int rows = n / stream_count;
    const std::size_t part = count / stream_count;

    struct Stream
    {
        cudaStream_t handle = nullptr;

        ~Stream()
        {
            if (handle)
            {
                cudaStreamDestroy(handle);
            }
        }
    };
    Stream streams[MAX_STREAMS];

    CheckCUDA(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));
    if (stream_count > 1)
    {
        CheckCUDA(cudaStreamSynchronize(nullptr));
    }

    for (int i = 0; i < stream_count; ++i)
    {
        cudaStream_t& stream = streams[i].handle;
        if (stream_count > 1)
        {
            CheckCUDA(cudaStreamCreate(&stream));
        }

        const std::size_t offset = i * part;
        CheckCUDA(cudaMemcpyAsync(d_a + offset, a.data() + offset, part * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
        LaunchKernel(d_a + offset, d_b, d_c + offset, n, rows, stream);
    }

    std::vector<float> res(count);
    for (int i = 0; i < stream_count; ++i)
    {
        const std::size_t offset = i * part;
        CheckCUDA(cudaMemcpyAsync(res.data() + offset, d_c + offset, part * sizeof(float),
                                  cudaMemcpyDeviceToHost, streams[i].handle));
    }
    for (int i = 0; i < stream_count; ++i)
    {
        CheckCUDA(cudaStreamSynchronize(streams[i].handle));
    }

    return res;
}

#include "block_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <stdexcept>

constexpr int BLOCK_SIZE = 16;
constexpr int TILE_SIZE = 128;
constexpr int STEP = 8;
constexpr int ROWS_PER_THREAD = TILE_SIZE / BLOCK_SIZE;
static_assert(ROWS_PER_THREAD == 8 && TILE_SIZE * STEP == 4 * BLOCK_SIZE * BLOCK_SIZE);

static void CheckCUDA(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

static __device__ void Accumulate(float4& sum, float value, float4 right)
{
    sum.x += value * right.x;
    sum.y += value * right.y;
    sum.z += value * right.z;
    sum.w += value * right.w;
}

static __device__ int TileRow(int y, int i)
{
    // Four consecutive rows in each half of the tile.
    return 4 * y + i % 4 + (i / 4) * (TILE_SIZE / 2);
}

// A 16 x 16 thread block computes a 128 x 128 tile, eight rows and eight columns per thread.
static __global__ void BlockGemmKernel(const float* __restrict__ a, const float* __restrict__ b,
                                       float* c, int n)
{
    __shared__ float tile_a[STEP][TILE_SIZE + 4];
    __shared__ float4 tile_b[STEP][TILE_SIZE / 4];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int tid = y * BLOCK_SIZE + x;
    const int row = blockIdx.y * TILE_SIZE;
    const int col = blockIdx.x * TILE_SIZE;
    const int a_row = tid / (STEP / 4);
    const int a_col = tid % (STEP / 4) * 4;
    const int b_row = tid / (TILE_SIZE / 4);
    const int b_col = tid % (TILE_SIZE / 4);
    float4 sums[ROWS_PER_THREAD][2] = {};

    for (int start = 0; start < n; start += STEP)
    {
        const float* left = a + static_cast<std::size_t>(row + a_row) * n + start + a_col;
        const float* right = b + static_cast<std::size_t>(start + b_row) * n + col + 4 * b_col;
        const float4 av = *reinterpret_cast<const float4*>(left);
        const float4 bv = *reinterpret_cast<const float4*>(right);

        // Transpose A so threads can read neighbouring rows from separate memory banks.
        __syncthreads();
        tile_a[a_col][a_row] = av.x;
        tile_a[a_col + 1][a_row] = av.y;
        tile_a[a_col + 2][a_row] = av.z;
        tile_a[a_col + 3][a_row] = av.w;
        tile_b[b_row][b_col] = bv;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < STEP; ++k)
        {
            const float4 b0 = tile_b[k][x];
            const float4 b1 = tile_b[k][x + BLOCK_SIZE];
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i)
            {
                const float value = tile_a[k][TileRow(y, i)];
                Accumulate(sums[i][0], value, b0);
                Accumulate(sums[i][1], value, b1);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
    {
        const std::size_t offset = static_cast<std::size_t>(row + TileRow(y, i)) * n + col;
        float4* output = reinterpret_cast<float4*>(c + offset);
        output[x] = sums[i][0];
        output[x + BLOCK_SIZE] = sums[i][1];
    }
}

static __global__ void BoundaryGemmKernel(const float* a, const float* b, float* c, int n)
{
    __shared__ float tile_a[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float tile_b[BLOCK_SIZE][BLOCK_SIZE];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int row = blockIdx.y * BLOCK_SIZE + y;
    const int col = blockIdx.x * BLOCK_SIZE + x;
    const std::size_t row_start = static_cast<std::size_t>(row) * n;
    float sum = 0.0f;

    for (int start = 0; start < n; start += BLOCK_SIZE)
    {
        tile_a[y][x] = row < n && start + x < n ? a[row_start + start + x] : 0.0f;
        tile_b[y][x] = col < n && start + y < n ? b[static_cast<std::size_t>(start + y) * n + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BLOCK_SIZE; ++k)
        {
            sum += tile_a[y][k] * tile_b[k][x];
        }
        __syncthreads();
    }

    if (row < n && col < n)
    {
        c[row_start + col] = sum;
    }
}

static void LaunchKernel(const float* d_a, const float* d_b, float* d_c, int n, int rows, cudaStream_t stream)
{
    const dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    if (n % TILE_SIZE == 0 && rows % TILE_SIZE == 0)
    {
        const dim3 grid(n / TILE_SIZE, rows / TILE_SIZE);
        BlockGemmKernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, n);
    }
    else
    {
        const dim3 grid((n + BLOCK_SIZE - 1) / BLOCK_SIZE, (rows + BLOCK_SIZE - 1) / BLOCK_SIZE);
        BoundaryGemmKernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, n);
    }
    CheckCUDA(cudaGetLastError());
}

std::vector<float> BlockGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n)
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
    const int stream_count = n >= 2048 && n % (TILE_SIZE * MAX_STREAMS) == 0 ? MAX_STREAMS : 1;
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

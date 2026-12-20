#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

namespace {

constexpr int TILE = 32;         // size of a matrix block (TILE x TILE)
constexpr int ROWS = 8;          // blockDim.y
constexpr int PER_THREAD = TILE / ROWS;  // C elements per thread (4)

// One CUDA block computes one TILE x TILE block of C.
// Block is 32 x 8 threads, each thread accumulates 4 elements of C
// (rows ty, ty+8, ty+16, ty+24) in registers.
__global__ void BlockGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE + tx;
    const int row0 = blockIdx.y * TILE + ty;

    float acc[PER_THREAD] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t = 0; t < n; t += TILE) {
        // 1-2. Load A block and B block into shared memory (coalesced).
#pragma unroll
        for (int r = 0; r < PER_THREAD; ++r) {
            const int lr = ty + r * ROWS;
            const int arow = blockIdx.y * TILE + lr;
            const int acol = t + tx;
            As[lr][tx] = (arow < n && acol < n) ? a[(size_t)arow * n + acol]
                                                : 0.0f;
            const int brow = t + lr;
            Bs[lr][tx] = (brow < n && col < n) ? b[(size_t)brow * n + col]
                                               : 0.0f;
        }
        // 3. Synchronize.
        __syncthreads();

        // 4. Multiply blocks and accumulate.
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            const float bv = Bs[k][tx];
#pragma unroll
            for (int r = 0; r < PER_THREAD; ++r) {
                acc[r] = fmaf(As[ty + r * ROWS][k], bv, acc[r]);
            }
        }
        // 5. Synchronize before the next blocks are loaded.
        __syncthreads();
    }

    // Dump result block to global memory.
    if (col < n) {
#pragma unroll
        for (int r = 0; r < PER_THREAD; ++r) {
            const int row = row0 + r * ROWS;
            if (row < n) c[(size_t)row * n + col] = acc[r];
        }
    }
}

struct DeviceBuffers {
    float *a = nullptr, *b = nullptr, *c = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;

    void Reserve(size_t count) {
        if (!stream) cudaStreamCreate(&stream);
        if (count <= capacity) return;
        if (a) cudaFree(a);
        if (b) cudaFree(b);
        if (c) cudaFree(c);
        cudaMalloc(&a, count * sizeof(float));
        cudaMalloc(&b, count * sizeof(float));
        cudaMalloc(&c, count * sizeof(float));
        capacity = count;
    }
};

DeviceBuffers g_buf;

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) return {};
    const size_t count = (size_t)n * n;
    const size_t bytes = count * sizeof(float);
    g_buf.Reserve(count);

    cudaMemcpyAsync(g_buf.a, a.data(), bytes, cudaMemcpyHostToDevice,
                    g_buf.stream);
    cudaMemcpyAsync(g_buf.b, b.data(), bytes, cudaMemcpyHostToDevice,
                    g_buf.stream);

    dim3 block(TILE, ROWS);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    BlockGemmKernel<<<grid, block, 0, g_buf.stream>>>(g_buf.a, g_buf.b,
                                                      g_buf.c, n);

    // Host allocation overlaps with the kernel.
    std::vector<float> c(count);

    cudaMemcpyAsync(c.data(), g_buf.c, bytes, cudaMemcpyDeviceToHost,
                    g_buf.stream);
    cudaStreamSynchronize(g_buf.stream);
    return c;
}

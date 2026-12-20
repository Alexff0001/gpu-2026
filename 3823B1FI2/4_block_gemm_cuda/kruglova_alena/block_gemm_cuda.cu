
#include "block_gemm_cuda.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>

#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif



#ifndef ROWS
#define ROWS 4
#endif

#ifndef COLS
#define COLS 4
#endif

#ifndef BLOCK_X
#define BLOCK_X 16
#endif

#define BLOCK_Y 8

__global__ void BlockGemmKernel(
    const float* a,
    const float* b,
    float* c,
    int n
) {
    constexpr int BM = BLOCK_Y * ROWS;
    constexpr int BN = BLOCK_X * COLS;
    constexpr int BK = TILE_SIZE;

    __shared__ float tileA[BM][BK];
    __shared__ float tileB[BK][BN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int tid = ty * BLOCK_X + tx;
    int threads = BLOCK_X * BLOCK_Y;

    int rowBase = blockIdx.y * BM;
    int colBase = blockIdx.x * BN;

    float sums[ROWS][COLS] = {};

    for (int t = 0; t < n; t += BK) {

        // Cooperative loading of matrix A
        for (int i = tid; i < BM * BK; i += threads) {
            int r = i / BK;
            int k = i % BK;

            tileA[r][k] =
                (rowBase + r < n && t + k < n)
                ? a[(rowBase + r) * n + t + k]
                : 0.0f;
        }

        // Cooperative loading of matrix B
        for (int i = tid; i < BK * BN; i += threads) {
            int k = i / BN;
            int j = i % BN;

            tileB[k][j] =
                (t + k < n && colBase + j < n)
                ? b[(t + k) * n + colBase + j]
                : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {

            float av[ROWS];
            float bv[COLS];

            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                av[r] = tileA[ty + r * BLOCK_Y][k];
            }

            #pragma unroll
            for (int j = 0; j < COLS; ++j) {
                bv[j] = tileB[k][tx + j * BLOCK_X];
            }

            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {

                #pragma unroll
                for (int j = 0; j < COLS; ++j) {
                    sums[r][j] += av[r] * bv[j];
                }
            }
        }

        __syncthreads();
    }

    // Write result to global memory
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {

        #pragma unroll
        for (int j = 0; j < COLS; ++j) {

            int row = rowBase + ty + r * BLOCK_Y;
            int col = colBase + tx + j * BLOCK_X;

            if (row < n && col < n) {
                c[row * n + col] = sums[r][j];
            }
        }
    }
}

static void checkCuda(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            cudaGetErrorString(error)
        );
    }
}

std::vector<float> BlockGemmCUDA(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int n
) {
    if (n <= 0) {
        return {};
    }

    const std::size_t count =
        static_cast<std::size_t>(n) * n;

    const std::size_t bytes = count * sizeof(float);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;

    std::vector<float> result;

    try {
        checkCuda(cudaMalloc(&d_a, bytes));
        checkCuda(cudaMalloc(&d_b, bytes));
        checkCuda(cudaMalloc(&d_c, bytes));

        checkCuda(cudaMemcpy(
            d_a, a.data(), bytes,
            cudaMemcpyHostToDevice
        ));

        checkCuda(cudaMemcpy(
            d_b, b.data(), bytes,
            cudaMemcpyHostToDevice
        ));

        
        dim3 block(BLOCK_X, BLOCK_Y);

        dim3 grid(
            (n + BLOCK_X * COLS - 1) /
                (BLOCK_X * COLS),

            (n + BLOCK_Y * ROWS - 1) /
                (BLOCK_Y * ROWS)
        );

        BlockGemmKernel<<<grid, block>>>(
            d_a, d_b, d_c, n
        );

        checkCuda(cudaGetLastError());

        result.resize(count);

        checkCuda(cudaMemcpy(
            result.data(), d_c, bytes,
            cudaMemcpyDeviceToHost
        ));
    }
    catch (...) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw;
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return result;
}

#include "block_gemm_cuda.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>

#ifndef ROWS
#define ROWS 8
#endif

namespace {

constexpr int TILE = 32;
constexpr int THREAD_ROWS = 8;
constexpr int BLOCK_ROWS = THREAD_ROWS * ROWS;

void CheckCUDA(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer {
    float* ptr = nullptr;

    explicit DeviceBuffer(std::size_t bytes) {
        CheckCUDA(cudaMalloc(
            reinterpret_cast<void**>(&ptr), bytes));
    }

    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

__global__ void BlockKernel(
    const float* a, const float* b, float* c, int n) {

    __shared__ float a_tile[BLOCK_ROWS][TILE];
    __shared__ float b_tile[TILE][TILE];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int col = blockIdx.x * TILE + x;
    const int first_row = blockIdx.y * BLOCK_ROWS;

    float sums[ROWS] = {};

    for (int base = 0; base < n; base += TILE) {
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int local_row = y + r * THREAD_ROWS;
            const int row = first_row + local_row;
            const int k = base + x;

            a_tile[local_row][x] =
                (row < n && k < n)
                ? a[std::size_t(row) * n + k] : 0.0f;
        }

        #pragma unroll
        for (int r = 0; r < TILE / THREAD_ROWS; ++r) {
            const int local_row = y + r * THREAD_ROWS;
            const int k = base + local_row;

            b_tile[local_row][x] =
                (k < n && col < n)
                ? b[std::size_t(k) * n + col] : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            const float value = b_tile[k][x];

            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                sums[r] = fmaf(
                    a_tile[y + r * THREAD_ROWS][k],
                    value, sums[r]);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int row = first_row + y + r * THREAD_ROWS;
        if (row < n && col < n)
            c[std::size_t(row) * n + col] = sums[r];
    }
}

}

std::vector<float> BlockGemmCUDA(
    const std::vector<float>& a,
    const std::vector<float>& b, int n) {

    if (n < 0)
        throw std::invalid_argument("Negative size");

    const std::size_t count = std::size_t(n) * n;

    if (a.size() != count || b.size() != count)
        throw std::invalid_argument("Invalid matrix size");

    if (n == 0) return {};

    const std::size_t bytes = count * sizeof(float);
    DeviceBuffer da(bytes), db(bytes), dc(bytes);

    CheckCUDA(cudaMemcpy(da.ptr, a.data(), bytes,
                         cudaMemcpyHostToDevice));
    CheckCUDA(cudaMemcpy(db.ptr, b.data(), bytes,
                         cudaMemcpyHostToDevice));

    const dim3 threads(TILE, THREAD_ROWS);
    const dim3 blocks(
        (n + TILE - 1) / TILE,
        (n + BLOCK_ROWS - 1) / BLOCK_ROWS);

    BlockKernel<<<blocks, threads>>>(
        da.ptr, db.ptr, dc.ptr, n);

    CheckCUDA(cudaGetLastError());

    std::vector<float> result(count);
    CheckCUDA(cudaMemcpy(result.data(), dc.ptr, bytes,
                         cudaMemcpyDeviceToHost));

    return result;
}
#include "naive_gemm_cuda.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace {

constexpr int THREADS_PER_BLOCK_X = 32;
constexpr int THREADS_PER_BLOCK_Y = 8;
constexpr int ELEMENTS_PER_THREAD_ROW = 4;
constexpr int ELEMENTS_PER_THREAD_COL = 4;

constexpr int TILE_WIDTH = THREADS_PER_BLOCK_X * ELEMENTS_PER_THREAD_COL;   // 128
constexpr int TILE_HEIGHT = THREADS_PER_BLOCK_Y * ELEMENTS_PER_THREAD_ROW;  // 32
constexpr int SIMPLE_BLOCK_DIM = 16;

__device__ __forceinline__ void FmaAccumulate4(float4& accumulator,
                                                float scalar_a,
                                                const float4& vec_b) {
    accumulator.x = fmaf(scalar_a, vec_b.x, accumulator.x);
    accumulator.y = fmaf(scalar_a, vec_b.y, accumulator.y);
    accumulator.z = fmaf(scalar_a, vec_b.z, accumulator.z);
    accumulator.w = fmaf(scalar_a, vec_b.w, accumulator.w);
}

__global__ void TiledGemmKernel(const float* __restrict__ mat_a,
                                const float* __restrict__ mat_b,
                                float* __restrict__ mat_c,
                                int matrix_size) {
    const int start_col = (blockIdx.x * THREADS_PER_BLOCK_X + threadIdx.x) * ELEMENTS_PER_THREAD_COL;
    const int start_row = (blockIdx.y * THREADS_PER_BLOCK_Y + threadIdx.y) * ELEMENTS_PER_THREAD_ROW;

    float4 accumulators[ELEMENTS_PER_THREAD_ROW];
#pragma unroll
    for (int row_idx = 0; row_idx < ELEMENTS_PER_THREAD_ROW; ++row_idx) {
        accumulators[row_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int k_offset = 0; k_offset < matrix_size; k_offset += 4) {
        const float4 b_vec_0 = *reinterpret_cast<const float4*>(mat_b + static_cast<size_t>(k_offset + 0) * matrix_size + start_col);
        const float4 b_vec_1 = *reinterpret_cast<const float4*>(mat_b + static_cast<size_t>(k_offset + 1) * matrix_size + start_col);
        const float4 b_vec_2 = *reinterpret_cast<const float4*>(mat_b + static_cast<size_t>(k_offset + 2) * matrix_size + start_col);
        const float4 b_vec_3 = *reinterpret_cast<const float4*>(mat_b + static_cast<size_t>(k_offset + 3) * matrix_size + start_col);

#pragma unroll
        for (int row_idx = 0; row_idx < ELEMENTS_PER_THREAD_ROW; ++row_idx) {
            const float4 a_vec = *reinterpret_cast<const float4*>(mat_a + static_cast<size_t>(start_row + row_idx) * matrix_size + k_offset);
            FmaAccumulate4(accumulators[row_idx], a_vec.x, b_vec_0);
            FmaAccumulate4(accumulators[row_idx], a_vec.y, b_vec_1);
            FmaAccumulate4(accumulators[row_idx], a_vec.z, b_vec_2);
            FmaAccumulate4(accumulators[row_idx], a_vec.w, b_vec_3);
        }
    }

#pragma unroll
    for (int row_idx = 0; row_idx < ELEMENTS_PER_THREAD_ROW; ++row_idx) {
        *reinterpret_cast<float4*>(mat_c + static_cast<size_t>(start_row + row_idx) * matrix_size + start_col) = accumulators[row_idx];
    }
}

__global__ void SimpleGemmKernel(const float* __restrict__ mat_a,
                                 const float* __restrict__ mat_b,
                                 float* __restrict__ mat_c,
                                 int matrix_size) {
    const int col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int row_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (row_idx < matrix_size && col_idx < matrix_size) {
        float sum_result = 0.0f;
        for (int k = 0; k < matrix_size; ++k) {
            sum_result = fmaf(mat_a[row_idx * matrix_size + k],
                             mat_b[k * matrix_size + col_idx],
                             sum_result);
        }
        mat_c[row_idx * matrix_size + col_idx] = sum_result;
    }
}

struct MatrixBufferPool {
    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_c = nullptr;
    size_t current_capacity = 0;
    cudaStream_t execution_stream = nullptr;

    MatrixBufferPool() {
        cudaStreamCreateWithFlags(&execution_stream, cudaStreamNonBlocking);
    }

    ~MatrixBufferPool() {
        if (device_a) cudaFree(device_a);
        if (device_b) cudaFree(device_b);
        if (device_c) cudaFree(device_c);
        if (execution_stream) cudaStreamDestroy(execution_stream);
    }

    void ResizeIfNeeded(size_t element_count) {
        if (element_count > current_capacity) {
            if (device_a) cudaFree(device_a);
            if (device_b) cudaFree(device_b);
            if (device_c) cudaFree(device_c);

            cudaMalloc(&device_a, element_count * sizeof(float));
            cudaMalloc(&device_b, element_count * sizeof(float));
            cudaMalloc(&device_c, element_count * sizeof(float));
            current_capacity = element_count;
        }
    }
};

MatrixBufferPool& GetGlobalBufferPool() {
    static MatrixBufferPool pool;
    return pool;
}

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }

    const size_t total_elements = static_cast<size_t>(n) * n;
    if (a.size() < total_elements || b.size() < total_elements) {
        return {};
    }
    const size_t memory_bytes = total_elements * sizeof(float);

    MatrixBufferPool& buffer_pool = GetGlobalBufferPool();
    buffer_pool.ResizeIfNeeded(total_elements);

    std::vector<float> result_c;
    std::thread host_alloc_thread([&result_c, total_elements] {
        result_c.resize(total_elements);
    });

    cudaMemcpyAsync(buffer_pool.device_a, a.data(), memory_bytes,
                   cudaMemcpyHostToDevice, buffer_pool.execution_stream);
    cudaMemcpyAsync(buffer_pool.device_b, b.data(), memory_bytes,
                   cudaMemcpyHostToDevice, buffer_pool.execution_stream);

    if (n >= TILE_WIDTH && (n % TILE_WIDTH == 0) && (n % TILE_HEIGHT == 0) && (n % 4 == 0)) {
        const dim3 block_dim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
        const dim3 grid_dim(n / TILE_WIDTH, n / TILE_HEIGHT);
        TiledGemmKernel<<<grid_dim, block_dim, 0, buffer_pool.execution_stream>>>(
            buffer_pool.device_a, buffer_pool.device_b, buffer_pool.device_c, n);
    } else {
        const int num_blocks = (n + SIMPLE_BLOCK_DIM - 1) / SIMPLE_BLOCK_DIM;
        const dim3 block_dim(SIMPLE_BLOCK_DIM, SIMPLE_BLOCK_DIM);
        const dim3 grid_dim(num_blocks, num_blocks);
        SimpleGemmKernel<<<grid_dim, block_dim, 0, buffer_pool.execution_stream>>>(
            buffer_pool.device_a, buffer_pool.device_b, buffer_pool.device_c, n);
    }

    host_alloc_thread.join();

    cudaMemcpyAsync(result_c.data(), buffer_pool.device_c, memory_bytes,
                   cudaMemcpyDeviceToHost, buffer_pool.execution_stream);
    cudaStreamSynchronize(buffer_pool.execution_stream);

    return result_c;
}

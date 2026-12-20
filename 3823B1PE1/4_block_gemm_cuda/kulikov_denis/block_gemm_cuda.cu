#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace {

constexpr int TILE_ROWS   = 64;
constexpr int TILE_COLS   = 64;
constexpr int TILE_DEPTH  = 16;
constexpr int ROWS_PER_THREAD = 4;
constexpr int COLS_PER_THREAD = 4;
constexpr int PAD_STRIDE  = 1;

constexpr int SMALL_BLOCK_SIZE = 16;

__device__ __forceinline__ float4 ReadVec4(const float* src) {
    return *reinterpret_cast<const float4*>(src);
}

__device__ __forceinline__ void WriteVec4(float* dst, float4 v) {
    *reinterpret_cast<float4*>(dst) = v;
}

__global__ void __launch_bounds__(256) SharedMemGemmKernel(
        const float* __restrict__ mat_a,
        const float* __restrict__ mat_b,
        float* __restrict__ mat_c,
        int n) {
    __shared__ float smem_a[TILE_ROWS][TILE_DEPTH + PAD_STRIDE];
    __shared__ float smem_b[TILE_DEPTH][TILE_COLS];

    const int thread_x = threadIdx.x;
    const int thread_y = threadIdx.y;
    const int linear_id = thread_y * blockDim.x + thread_x;

    const int a_load_row = linear_id / (TILE_DEPTH / 4);
    const int a_load_col = (linear_id % (TILE_DEPTH / 4)) * 4;

    const int b_load_row = linear_id / (TILE_COLS / 4);
    const int b_load_col = (linear_id % (TILE_COLS / 4)) * 4;

    const int tile_row_start = blockIdx.y * TILE_ROWS;
    const int tile_col_start = blockIdx.x * TILE_COLS;

    float result_tile[ROWS_PER_THREAD][COLS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        #pragma unroll
        for (int j = 0; j < COLS_PER_THREAD; ++j) {
            result_tile[i][j] = 0.0f;
        }
    }

    for (int step_k = 0; step_k < n; step_k += TILE_DEPTH) {
        const float* src_a_ptr = mat_a + (tile_row_start + a_load_row) * n
                                       + (step_k + a_load_col);
        const float4 loaded_a = ReadVec4(src_a_ptr);
        smem_a[a_load_row][a_load_col + 0] = loaded_a.x;
        smem_a[a_load_row][a_load_col + 1] = loaded_a.y;
        smem_a[a_load_row][a_load_col + 2] = loaded_a.z;
        smem_a[a_load_row][a_load_col + 3] = loaded_a.w;

        const float* src_b_ptr = mat_b + (step_k + b_load_row) * n
                                       + (tile_col_start + b_load_col);
        const float4 loaded_b = ReadVec4(src_b_ptr);
        WriteVec4(&smem_b[b_load_row][b_load_col], loaded_b);

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_DEPTH; ++k) {
            float a_frag[ROWS_PER_THREAD];
            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                a_frag[i] = smem_a[thread_y * ROWS_PER_THREAD + i][k];
            }

            const float4 b_frag = ReadVec4(&smem_b[k][thread_x * COLS_PER_THREAD]);

            #pragma unroll
            for (int i = 0; i < ROWS_PER_THREAD; ++i) {
                result_tile[i][0] = fmaf(a_frag[i], b_frag.x, result_tile[i][0]);
                result_tile[i][1] = fmaf(a_frag[i], b_frag.y, result_tile[i][1]);
                result_tile[i][2] = fmaf(a_frag[i], b_frag.z, result_tile[i][2]);
                result_tile[i][3] = fmaf(a_frag[i], b_frag.w, result_tile[i][3]);
            }
        }

        __syncthreads();
    }

    const int c_row_start = tile_row_start + thread_y * ROWS_PER_THREAD;
    const int c_col_start = tile_col_start + thread_x * COLS_PER_THREAD;

    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        float* dst_ptr = mat_c + (c_row_start + i) * n + c_col_start;
        WriteVec4(dst_ptr, make_float4(result_tile[i][0], result_tile[i][1],
                                       result_tile[i][2], result_tile[i][3]));
    }
}

__global__ void FallbackBlockKernel(const float* __restrict__ mat_a,
                                    const float* __restrict__ mat_b,
                                    float* __restrict__ mat_c,
                                    int n) {
    __shared__ float smem_a[SMALL_BLOCK_SIZE][SMALL_BLOCK_SIZE];
    __shared__ float smem_b[SMALL_BLOCK_SIZE][SMALL_BLOCK_SIZE];

    const int thread_x = threadIdx.x;
    const int thread_y = threadIdx.y;
    const int global_row = blockIdx.y * SMALL_BLOCK_SIZE + thread_y;
    const int global_col = blockIdx.x * SMALL_BLOCK_SIZE + thread_x;

    float partial_sum = 0.0f;
    for (int step_k = 0; step_k < n; step_k += SMALL_BLOCK_SIZE) {
        smem_a[thread_y][thread_x] =
            (global_row < n && (step_k + thread_x) < n)
                ? mat_a[global_row * n + step_k + thread_x] : 0.0f;
        smem_b[thread_y][thread_x] =
            ((step_k + thread_y) < n && global_col < n)
                ? mat_b[(step_k + thread_y) * n + global_col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < SMALL_BLOCK_SIZE; ++k) {
            partial_sum = fmaf(smem_a[thread_y][k], smem_b[k][thread_x], partial_sum);
        }
        __syncthreads();
    }

    if (global_row < n && global_col < n) {
        mat_c[global_row * n + global_col] = partial_sum;
    }
}

struct CudaMemArena {
    float* gpu_a = nullptr;
    float* gpu_b = nullptr;
    float* gpu_c = nullptr;
    size_t allocated_elems = 0;
    cudaStream_t work_stream = nullptr;

    CudaMemArena() {
        cudaStreamCreateWithFlags(&work_stream, cudaStreamNonBlocking);
    }

    ~CudaMemArena() {
        if (gpu_a) cudaFree(gpu_a);
        if (gpu_b) cudaFree(gpu_b);
        if (gpu_c) cudaFree(gpu_c);
        if (work_stream) cudaStreamDestroy(work_stream);
    }

    void GrowTo(size_t elements) {
        if (elements > allocated_elems) {
            if (gpu_a) cudaFree(gpu_a);
            if (gpu_b) cudaFree(gpu_b);
            if (gpu_c) cudaFree(gpu_c);
            cudaMalloc(&gpu_a, elements * sizeof(float));
            cudaMalloc(&gpu_b, elements * sizeof(float));
            cudaMalloc(&gpu_c, elements * sizeof(float));
            allocated_elems = elements;
        }
    }
};

CudaMemArena& GlobalArena() {
    static CudaMemArena arena;
    return arena;
}

} // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }

    const size_t total_elements = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t byte_size = total_elements * sizeof(float);

    CudaMemArena& arena = GlobalArena();
    arena.GrowTo(total_elements);

    std::vector<float> result;
    std::thread alloc_worker([&result, total_elements]() {
        result.resize(total_elements);
    });

    const bool is_a_pinned =
        (cudaHostRegister(const_cast<float*>(a.data()), byte_size,
                          cudaHostRegisterDefault) == cudaSuccess);
    const bool is_b_pinned =
        (cudaHostRegister(const_cast<float*>(b.data()), byte_size,
                          cudaHostRegisterDefault) == cudaSuccess);

    cudaMemcpyAsync(arena.gpu_a, a.data(), byte_size,
                    cudaMemcpyHostToDevice, arena.work_stream);
    cudaMemcpyAsync(arena.gpu_b, b.data(), byte_size,
                    cudaMemcpyHostToDevice, arena.work_stream);

    if (n >= TILE_ROWS && (n % TILE_ROWS == 0) && (n % TILE_COLS == 0)) {
        dim3 block(TILE_COLS / COLS_PER_THREAD, TILE_ROWS / ROWS_PER_THREAD);
        dim3 grid(n / TILE_COLS, n / TILE_ROWS);
        SharedMemGemmKernel<<<grid, block, 0, arena.work_stream>>>(
            arena.gpu_a, arena.gpu_b, arena.gpu_c, n);
    } else {
        dim3 block(SMALL_BLOCK_SIZE, SMALL_BLOCK_SIZE);
        dim3 grid((n + SMALL_BLOCK_SIZE - 1) / SMALL_BLOCK_SIZE,
                  (n + SMALL_BLOCK_SIZE - 1) / SMALL_BLOCK_SIZE);
        FallbackBlockKernel<<<grid, block, 0, arena.work_stream>>>(
            arena.gpu_a, arena.gpu_b, arena.gpu_c, n);
    }

    alloc_worker.join();

    const bool is_out_pinned =
        (cudaHostRegister(result.data(), byte_size,
                          cudaHostRegisterDefault) == cudaSuccess);

    cudaMemcpyAsync(result.data(), arena.gpu_c, byte_size,
                    cudaMemcpyDeviceToHost, arena.work_stream);
    cudaStreamSynchronize(arena.work_stream);

    if (is_a_pinned)  cudaHostUnregister(const_cast<float*>(a.data()));
    if (is_b_pinned)  cudaHostUnregister(const_cast<float*>(b.data()));
    if (is_out_pinned) cudaHostUnregister(result.data());

    return result;
}

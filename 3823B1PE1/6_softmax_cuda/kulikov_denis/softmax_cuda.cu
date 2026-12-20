#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <thread>
#include <vector>

namespace {

constexpr int THREAD_BLOCK = 256;
constexpr int CACHE_LIMIT  = 4096;

__device__ __forceinline__ float BlockReduceMax(float value, float* scratch) {
    const int lane = threadIdx.x;
    scratch[lane] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            scratch[lane] = fmaxf(scratch[lane], scratch[lane + stride]);
        }
        __syncthreads();
    }
    return scratch[0];
}

__device__ __forceinline__ float BlockReduceSum(float value, float* scratch) {
    const int lane = threadIdx.x;
    scratch[lane] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            scratch[lane] += scratch[lane + stride];
        }
        __syncthreads();
    }
    return scratch[0];
}

__global__ void __launch_bounds__(THREAD_BLOCK) SoftmaxCachedKernel(
        const float* __restrict__ src,
        float* __restrict__ dst,
        int row_len) {
    __shared__ float row_cache[CACHE_LIMIT];
    __shared__ float scratch[THREAD_BLOCK];

    const int base = blockIdx.x * row_len;
    const int lane = threadIdx.x;

    float partial_max = -INFINITY;
    for (int i = lane; i < row_len; i += blockDim.x) {
        const float v = src[base + i];
        row_cache[i] = v;
        partial_max = fmaxf(partial_max, v);
    }
    const float row_max = BlockReduceMax(partial_max, scratch);

    float partial_sum = 0.0f;
    for (int i = lane; i < row_len; i += blockDim.x) {
        const float e = __expf(row_cache[i] - row_max);
        row_cache[i] = e;          // keep exp result in cache
        partial_sum += e;
    }
    const float row_sum = BlockReduceSum(partial_sum, scratch);
    const float scale = 1.0f / row_sum;

    for (int i = lane; i < row_len; i += blockDim.x) {
        dst[base + i] = row_cache[i] * scale;
    }
}

__global__ void __launch_bounds__(THREAD_BLOCK) SoftmaxStreamedKernel(
        const float* __restrict__ src,
        float* __restrict__ dst,
        int row_len) {
    __shared__ float scratch[THREAD_BLOCK];

    const int base = blockIdx.x * row_len;
    const int lane = threadIdx.x;

    float partial_max = -INFINITY;
    for (int i = lane; i < row_len; i += blockDim.x) {
        partial_max = fmaxf(partial_max, src[base + i]);
    }
    const float row_max = BlockReduceMax(partial_max, scratch);

    float partial_sum = 0.0f;
    for (int i = lane; i < row_len; i += blockDim.x) {
        partial_sum += __expf(src[base + i] - row_max);
    }
    const float row_sum = BlockReduceSum(partial_sum, scratch);
    const float scale = 1.0f / row_sum;

    for (int i = lane; i < row_len; i += blockDim.x) {
        dst[base + i] = __expf(src[base + i] - row_max) * scale;
    }
}

struct GpuStoragePool {
    float* pool_in  = nullptr;
    float* pool_out = nullptr;
    std::size_t pool_cap = 0;
    cudaStream_t pool_stream = nullptr;

    GpuStoragePool() {
        cudaStreamCreateWithFlags(&pool_stream, cudaStreamNonBlocking);
    }

    ~GpuStoragePool() {
        if (pool_in)  cudaFree(pool_in);
        if (pool_out) cudaFree(pool_out);
        if (pool_stream) cudaStreamDestroy(pool_stream);
    }

    bool Expand(std::size_t elements) {
        if (elements <= pool_cap) return true;

        if (pool_in)  cudaFree(pool_in);
        if (pool_out) cudaFree(pool_out);
        pool_in = pool_out = nullptr;

        const std::size_t bytes = elements * sizeof(float);
        if (cudaMalloc(&pool_in, bytes) != cudaSuccess) return false;
        if (cudaMalloc(&pool_out, bytes) != cudaSuccess) {
            cudaFree(pool_in);
            pool_in = nullptr;
            return false;
        }
        pool_cap = elements;
        return true;
    }
};

GpuStoragePool& PoolInstance() {
    static GpuStoragePool pool;
    return pool;
}

} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty() || row_count <= 0) return {};

    const int row_len = static_cast<int>(input.size() / row_count);
    if (row_len <= 0) return {};

    const std::size_t total = input.size();
    const std::size_t bytes = total * sizeof(float);

    std::vector<float> result;
    std::thread host_alloc([&result, total]() {
        result.resize(total);
    });

    GpuStoragePool& pool = PoolInstance();
    if (!pool.Expand(total)) {
        host_alloc.join();
        return {};
    }

    cudaMemcpyAsync(pool.pool_in, input.data(), bytes,
                    cudaMemcpyHostToDevice, pool.pool_stream);

    if (row_len <= CACHE_LIMIT) {
        SoftmaxCachedKernel<<<row_count, THREAD_BLOCK, 0, pool.pool_stream>>>(
            pool.pool_in, pool.pool_out, row_len);
    } else {
        SoftmaxStreamedKernel<<<row_count, THREAD_BLOCK, 0, pool.pool_stream>>>(
            pool.pool_in, pool.pool_out, row_len);
    }

    if (cudaGetLastError() != cudaSuccess) {
        host_alloc.join();
        return {};
    }

    host_alloc.join();

    cudaMemcpyAsync(result.data(), pool.pool_out, bytes,
                    cudaMemcpyDeviceToHost, pool.pool_stream);
    cudaStreamSynchronize(pool.pool_stream);

    return result;
}

#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kThreads = 256;

inline void ok_cuda(cudaError_t status, const char* where) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
    }
}

class RowBuffer {
public:
    RowBuffer() = default;
    ~RowBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }
    RowBuffer(const RowBuffer&) = delete;
    RowBuffer& operator=(const RowBuffer&) = delete;

    void ensure(std::size_t elems) {
        if (elems <= elems_) {
            return;
        }
        float* fresh = nullptr;
        ok_cuda(cudaMalloc(reinterpret_cast<void**>(&fresh), elems * sizeof(float)),
                "cudaMalloc");
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
        ptr_ = fresh;
        elems_ = elems;
    }

    float* get() const { return ptr_; }

private:
    float* ptr_ = nullptr;
    std::size_t elems_ = 0;
};

template <bool IsMax>
__device__ float block_reduce(float v) {
    __shared__ float scratch[kThreads / 32];
    const int lane = threadIdx.x & 31;

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, v, d);
        v = IsMax ? fmaxf(v, o) : (v + o);
    }
    if (lane == 0) {
        scratch[threadIdx.x >> 5] = v;
    }
    __syncthreads();

    const int warps = kThreads / 32;
    v = (threadIdx.x < warps) ? scratch[threadIdx.x]
                              : (IsMax ? -CUDART_INF_F : 0.0f);
    if (threadIdx.x < 32) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float o = __shfl_down_sync(0xffffffffu, v, d);
            v = IsMax ? fmaxf(v, o) : (v + o);
        }
        if (lane == 0) {
            scratch[0] = v;
        }
    }
    __syncthreads();
    return scratch[0];
}

template <int PerThread>
__global__ void softmax_cached_kernel(float* data, std::size_t width) {
    float* row = data + static_cast<std::size_t>(blockIdx.x) * width;
    float reg[PerThread];
    float rowMax = -CUDART_INF_F;

#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        const std::size_t col = threadIdx.x + static_cast<std::size_t>(i) * kThreads;
        reg[i] = (col < width) ? row[col] : -CUDART_INF_F;
        rowMax = fmaxf(rowMax, reg[i]);
    }
    rowMax = block_reduce<true>(rowMax);

    float rowSum = 0.0f;
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        reg[i] = __expf(reg[i] - rowMax);
        rowSum += reg[i];
    }
    const float inv = 1.0f / block_reduce<false>(rowSum);

#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        const std::size_t col = threadIdx.x + static_cast<std::size_t>(i) * kThreads;
        if (col < width) {
            row[col] = reg[i] * inv;
        }
    }
}

__global__ void softmax_streaming_kernel(float* data, std::size_t width) {
    float* row = data + static_cast<std::size_t>(blockIdx.x) * width;

    float rowMax = -CUDART_INF_F;
    for (std::size_t col = threadIdx.x; col < width; col += kThreads) {
        rowMax = fmaxf(rowMax, row[col]);
    }
    rowMax = block_reduce<true>(rowMax);

    float rowSum = 0.0f;
    for (std::size_t col = threadIdx.x; col < width; col += kThreads) {
        rowSum += __expf(row[col] - rowMax);
    }
    const float inv = 1.0f / block_reduce<false>(rowSum);

    for (std::size_t col = threadIdx.x; col < width; col += kThreads) {
        row[col] = __expf(row[col] - rowMax) * inv;
    }
}

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0 || input.size() % static_cast<std::size_t>(row_count) != 0) {
        throw std::invalid_argument("SoftmaxCUDA: invalid row_count");
    }
    if (input.empty()) {
        return {};
    }

    const std::size_t total = input.size();
    const std::size_t width = total / static_cast<std::size_t>(row_count);
    const std::size_t bytes = total * sizeof(float);

    static thread_local RowBuffer buf;
    buf.ensure(total);

    auto outFuture = std::async(std::launch::async, [total] { return std::vector<float>(total); });

    ok_cuda(cudaMemcpyAsync(buf.get(), input.data(), bytes, cudaMemcpyHostToDevice, 0),
            "cudaMemcpyAsync(H2D)");

    if (width <= kThreads) {
        softmax_cached_kernel<1><<<row_count, kThreads>>>(buf.get(), width);
    } else if (width <= kThreads * 8) {
        softmax_cached_kernel<8><<<row_count, kThreads>>>(buf.get(), width);
    } else if (width <= kThreads * 32) {
        softmax_cached_kernel<32><<<row_count, kThreads>>>(buf.get(), width);
    } else if (width <= kThreads * 64) {
        softmax_cached_kernel<64><<<row_count, kThreads>>>(buf.get(), width);
    } else {
        softmax_streaming_kernel<<<row_count, kThreads>>>(buf.get(), width);
    }
    ok_cuda(cudaGetLastError(), "kernel launch");

    ok_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<float> result = outFuture.get();
    ok_cuda(cudaMemcpyAsync(result.data(), buf.get(), bytes, cudaMemcpyDeviceToHost, 0),
            "cudaMemcpyAsync(D2H)");
    ok_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    return result;
}
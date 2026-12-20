#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <cfloat>
#include <cstddef>

namespace {

constexpr int kMaxBlockSize = 256;
constexpr int kMaxSharedFloats = 11264;

__device__ __forceinline__ float WarpReduceMax(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float WarpReduceSum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float BlockReduceMax(float val, float* shared_reduce) {
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    val = WarpReduceMax(val);
    if (lane == 0) {
        shared_reduce[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < num_warps) ? shared_reduce[lane] : -FLT_MAX;
        val = WarpReduceMax(val);
        if (lane == 0) {
            shared_reduce[0] = val;
        }
    }
    __syncthreads();
    return shared_reduce[0];
}

__device__ __forceinline__ float BlockReduceSum(float val, float* shared_reduce) {
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    val = WarpReduceSum(val);
    if (lane == 0) {
        shared_reduce[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < num_warps) ? shared_reduce[lane] : 0.0f;
        val = WarpReduceSum(val);
        if (lane == 0) {
            shared_reduce[0] = val;
        }
    }
    __syncthreads();
    return shared_reduce[0];
}

__global__ void SoftmaxSharedKernel(float* __restrict__ data, int row_size) {
    extern __shared__ float smem[];
    float* reduce_buf = smem;
    float* row_cache = smem + 32;

    const std::size_t row_offset = static_cast<std::size_t>(blockIdx.x) * row_size;
    float* row_ptr = data + row_offset;

    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    float local_max = -FLT_MAX;
    if ((row_size & 3) == 0) {
        const int vec_count = row_size >> 2;
        const float4* __restrict__ in_vec = reinterpret_cast<const float4*>(row_ptr);
        float4* __restrict__ cache_vec = reinterpret_cast<float4*>(row_cache);
        for (int i = tid; i < vec_count; i += stride) {
            const float4 v = in_vec[i];
            cache_vec[i] = v;
            local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int i = tid; i < row_size; i += stride) {
            const float v = row_ptr[i];
            row_cache[i] = v;
            local_max = fmaxf(local_max, v);
        }
    }

    const float row_max = BlockReduceMax(local_max, reduce_buf);

    float local_sum = 0.0f;
    for (int i = tid; i < row_size; i += stride) {
        const float e = __expf(row_cache[i] - row_max);
        row_cache[i] = e;
        local_sum += e;
    }

    const float row_sum = BlockReduceSum(local_sum, reduce_buf);
    const float inv_sum = 1.0f / row_sum;

    if ((row_size & 3) == 0) {
        const int vec_count = row_size >> 2;
        const float4* __restrict__ cache_vec = reinterpret_cast<const float4*>(row_cache);
        float4* __restrict__ out_vec = reinterpret_cast<float4*>(row_ptr);
        for (int i = tid; i < vec_count; i += stride) {
            float4 v = cache_vec[i];
            v.x *= inv_sum;
            v.y *= inv_sum;
            v.z *= inv_sum;
            v.w *= inv_sum;
            out_vec[i] = v;
        }
    } else {
        for (int i = tid; i < row_size; i += stride) {
            row_ptr[i] = row_cache[i] * inv_sum;
        }
    }
}

__global__ void SoftmaxGlobalFallbackKernel(float* __restrict__ data, int row_size) {
    __shared__ float reduce_buf[32];

    const std::size_t row_offset = static_cast<std::size_t>(blockIdx.x) * row_size;
    float* row_ptr = data + row_offset;

    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    float local_max = -FLT_MAX;
    for (int i = tid; i < row_size; i += stride) {
        local_max = fmaxf(local_max, row_ptr[i]);
    }
    const float row_max = BlockReduceMax(local_max, reduce_buf);

    float local_sum = 0.0f;
    for (int i = tid; i < row_size; i += stride) {
        const float e = __expf(row_ptr[i] - row_max);
        row_ptr[i] = e;
        local_sum += e;
    }
    const float row_sum = BlockReduceSum(local_sum, reduce_buf);
    const float inv_sum = 1.0f / row_sum;

    for (int i = tid; i < row_size; i += stride) {
        row_ptr[i] *= inv_sum;
    }
}

class DeviceBuffer {
public:
    float* ptr = nullptr;
    std::size_t capacity_bytes = 0;

    float* Get(std::size_t required_bytes) {
        if (required_bytes > capacity_bytes) {
            if (ptr != nullptr) {
                cudaFree(ptr);
            }
            cudaMalloc(&ptr, required_bytes);
            capacity_bytes = required_bytes;
        }
        return ptr;
    }

    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
};

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0 || input.empty()) {
        return {};
    }

    const std::size_t total_size = input.size();
    const int row_size = static_cast<int>(total_size / static_cast<std::size_t>(row_count));
    if (row_size <= 0) {
        return {};
    }

    const std::size_t bytes = total_size * sizeof(float);

    static DeviceBuffer d_buffer;
    float* d_data = d_buffer.Get(bytes);

    cudaMemcpyAsync(d_data, input.data(), bytes, cudaMemcpyHostToDevice, 0);

    int block_size = kMaxBlockSize;
    if (row_size < kMaxBlockSize) {
        block_size = 32;
        while (block_size < row_size) {
            block_size <<= 1;
        }
    }

    if (row_size <= kMaxSharedFloats) {
        const std::size_t shared_bytes = static_cast<std::size_t>(row_size + 32) * sizeof(float);
        SoftmaxSharedKernel<<<row_count, block_size, shared_bytes, 0>>>(d_data, row_size);
    } else {
        SoftmaxGlobalFallbackKernel<<<row_count, block_size, 0, 0>>>(d_data, row_size);
    }

    std::vector<float> result(total_size);

    cudaMemcpy(result.data(), d_data, bytes, cudaMemcpyDeviceToHost);

    return result;
}

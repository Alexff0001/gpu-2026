#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <thread>

namespace {

__device__ float WarpReduceMax(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ float WarpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ float BlockReduceMax(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = WarpReduceMax(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    if (wid == 0) {
        val = (lane < num_warps) ? smem[lane] : -FLT_MAX;
        val = WarpReduceMax(val);
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ float BlockReduceSum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    val = WarpReduceSum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    if (wid == 0) {
        val = (lane < num_warps) ? smem[lane] : 0.0f;
        val = WarpReduceSum(val);
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__global__ void SoftmaxScalarKernel(float* data, int row_size) {
    __shared__ float smem[32];
    float* row = data + static_cast<size_t>(blockIdx.x) * row_size;
    int tid = threadIdx.x;

    float local_max = -FLT_MAX;
    for (int i = tid; i < row_size; i += blockDim.x) {
        local_max = fmaxf(local_max, row[i]);
    }
    float row_max = BlockReduceMax(local_max, smem);

    float local_sum = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x) {
        float val = expf(row[i] - row_max);
        row[i] = val;
        local_sum += val;
    }
    float inv_sum = 1.0f / BlockReduceSum(local_sum, smem);

    for (int i = tid; i < row_size; i += blockDim.x) {
        row[i] *= inv_sum;
    }
}

__global__ void SoftmaxVec4Kernel(float4* data, int row_size4) {
    __shared__ float smem[32];
    float4* row = data + static_cast<size_t>(blockIdx.x) * row_size4;
    int tid = threadIdx.x;

    float local_max = -FLT_MAX;
    for (int i = tid; i < row_size4; i += blockDim.x) {
        float4 v = row[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    float row_max = BlockReduceMax(local_max, smem);

    float local_sum = 0.0f;
    for (int i = tid; i < row_size4; i += blockDim.x) {
        float4 v = row[i];
        v.x = expf(v.x - row_max);
        v.y = expf(v.y - row_max);
        v.z = expf(v.z - row_max);
        v.w = expf(v.w - row_max);
        row[i] = v;
        local_sum += (v.x + v.y) + (v.z + v.w);
    }
    float inv_sum = 1.0f / BlockReduceSum(local_sum, smem);

    for (int i = tid; i < row_size4; i += blockDim.x) {
        float4 v = row[i];
        v.x *= inv_sum;
        v.y *= inv_sum;
        v.z *= inv_sum;
        v.w *= inv_sum;
        row[i] = v;
    }
}

struct DeviceBuffer {
    float* ptr = nullptr;
    size_t capacity = 0;

    float* Get(size_t count) {
        if (count > capacity) {
            if (ptr != nullptr) {
                cudaFree(ptr);
            }
            cudaMalloc(&ptr, count * sizeof(float));
            capacity = count;
        }
        return ptr;
    }

    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
};

DeviceBuffer g_device_mem;

int SelectBlockSize(int work_items) {
    if (work_items >= 512) return 512;
    if (work_items >= 256) return 256;
    if (work_items >= 128) return 128;
    if (work_items >= 64) return 64;
    return 32;
}

}

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty() || row_count <= 0) {
        return {};
    }

    size_t total = input.size();
    int row_size = static_cast<int>(total / static_cast<size_t>(row_count));
    if (row_size <= 0) {
        return {};
    }

    size_t bytes = total * sizeof(float);
    float* d_data = g_device_mem.Get(total);

    std::vector<float> output;
    std::thread alloc_thread([&output, total] { output.resize(total); });

    cudaMemcpy(d_data, input.data(), bytes, cudaMemcpyHostToDevice);

    unsigned int grid_size = static_cast<unsigned int>(row_count);
    if (row_size >= 4 && (row_size % 4 == 0)) {
        int row_size4 = row_size >> 2;
        int block_size = SelectBlockSize(row_size4);
        SoftmaxVec4Kernel<<<grid_size, block_size>>>(
            reinterpret_cast<float4*>(d_data), row_size4);
    } else {
        int block_size = SelectBlockSize(row_size);
        SoftmaxScalarKernel<<<grid_size, block_size>>>(d_data, row_size);
    }

    alloc_thread.join();

    cudaMemcpy(output.data(), d_data, bytes, cudaMemcpyDeviceToHost);

    return output;
}

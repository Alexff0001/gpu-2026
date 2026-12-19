#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK(call)                                         \
    do {                                                         \
        cudaError_t error = (call);                              \
        if (error != cudaSuccess) {                              \
            throw std::runtime_error(cudaGetErrorString(error)); \
        }                                                        \
    } while (false)

namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE = 256;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

struct MaxSum {
    float max_val;
    float sum_val;
};

__device__ __forceinline__ bool IsAligned16(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0;
}

__device__ __forceinline__ MaxSum CombineMaxSum(MaxSum a, MaxSum b) {
    if (a.max_val > b.max_val) {
        return {a.max_val, a.sum_val + b.sum_val * __expf(b.max_val - a.max_val)};
    }
    return {b.max_val, b.sum_val + a.sum_val * __expf(a.max_val - b.max_val)};
}

__device__ __forceinline__ float WarpReduceMax(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float WarpReduceSum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ MaxSum WarpReduceMaxSum(MaxSum val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        MaxSum other{
            __shfl_xor_sync(0xffffffffu, val.max_val, offset),
            __shfl_xor_sync(0xffffffffu, val.sum_val, offset)
        };
        val = CombineMaxSum(val, other);
    }
    return val;
}

// Кэширование строки в shared memory + векторизация float4.
__global__ void SoftmaxCachedSmemKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;

    const std::size_t offset = static_cast<std::size_t>(row) * row_size;
    const float* row_in = input + offset;
    float* row_out = output + offset;

    extern __shared__ float smem[];
    float* warp_buf = smem;
    float* row_buf = smem + NUM_WARPS;

    const bool vec_ok = ((row_size & 3) == 0) &&
                        IsAligned16(row_in) &&
                        IsAligned16(row_out) &&
                        IsAligned16(row_buf);

    float local_max = -FLT_MAX;

    if (vec_ok) {
        const int vec_count = row_size >> 2;
        const auto* in_vec = reinterpret_cast<const float4*>(row_in);
        auto* buf_vec = reinterpret_cast<float4*>(row_buf);

        for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
            float4 v = in_vec[i];
            buf_vec[i] = v;
            local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int i = tid; i < row_size; i += BLOCK_SIZE) {
            float v = __ldg(row_in + i);
            row_buf[i] = v;
            local_max = fmaxf(local_max, v);
        }
    }

    local_max = WarpReduceMax(local_max);
    if (lane == 0) {
        warp_buf[warp_id] = local_max;
    }
    __syncthreads();

    float row_max = -FLT_MAX;
    if (warp_id == 0) {
        float m = (lane < NUM_WARPS) ? warp_buf[lane] : -FLT_MAX;
        m = WarpReduceMax(m);
        if (lane == 0) {
            warp_buf[0] = m;
        }
    }
    __syncthreads();
    row_max = warp_buf[0];

    float local_sum = 0.f;

    if (vec_ok) {
        const int vec_count = row_size >> 2;
        auto* buf_vec = reinterpret_cast<float4*>(row_buf);

        for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
            float4 v = buf_vec[i];
            v.x = __expf(v.x - row_max);
            v.y = __expf(v.y - row_max);
            v.z = __expf(v.z - row_max);
            v.w = __expf(v.w - row_max);
            buf_vec[i] = v;
            local_sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int i = tid; i < row_size; i += BLOCK_SIZE) {
            float e = __expf(row_buf[i] - row_max);
            row_buf[i] = e;
            local_sum += e;
        }
    }

    local_sum = WarpReduceSum(local_sum);
    if (lane == 0) {
        warp_buf[warp_id] = local_sum;
    }
    __syncthreads();

    float row_sum = 0.f;
    if (warp_id == 0) {
        float s = (lane < NUM_WARPS) ? warp_buf[lane] : 0.f;
        s = WarpReduceSum(s);
        if (lane == 0) {
            warp_buf[0] = s;
        }
    }
    __syncthreads();
    row_sum = warp_buf[0];

    const float inv_sum = 1.f / row_sum;

    if (vec_ok) {
        const int vec_count = row_size >> 2;
        const auto* buf_vec = reinterpret_cast<const float4*>(row_buf);
        auto* out_vec = reinterpret_cast<float4*>(row_out);

        for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
            float4 e = buf_vec[i];
            out_vec[i] = make_float4(
                e.x * inv_sum,
                e.y * inv_sum,
                e.z * inv_sum,
                e.w * inv_sum
            );
        }
    } else {
        for (int i = tid; i < row_size; i += BLOCK_SIZE) {
            row_out[i] = row_buf[i] * inv_sum;
        }
    }
}

// Online Softmax для длинных строк (без ограничения по shared memory на строку).
__global__ void SoftmaxOnlineKernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;

    const std::size_t offset = static_cast<std::size_t>(row) * row_size;
    const float* row_in = input + offset;
    float* row_out = output + offset;

    __shared__ float warp_max[NUM_WARPS];
    __shared__ float warp_sum[NUM_WARPS];

    MaxSum local{-FLT_MAX, 0.f};

    const bool vec_ok = ((row_size & 3) == 0) &&
                        IsAligned16(row_in) &&
                        IsAligned16(row_out);

    if (vec_ok) {
        const int vec_count = row_size >> 2;
        const auto* in_vec = reinterpret_cast<const float4*>(row_in);

        for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
            float4 v = in_vec[i];
            float block_m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            float block_s = __expf(v.x - block_m) +
                            __expf(v.y - block_m) +
                            __expf(v.z - block_m) +
                            __expf(v.w - block_m);
            local = CombineMaxSum(local, MaxSum{block_m, block_s});
        }
    } else {
        for (int i = tid; i < row_size; i += BLOCK_SIZE) {
            float v = __ldg(row_in + i);
            local = CombineMaxSum(local, MaxSum{v, 1.f});
        }
    }

    local = WarpReduceMaxSum(local);
    if (lane == 0) {
        warp_max[warp_id] = local.max_val;
        warp_sum[warp_id] = local.sum_val;
    }
    __syncthreads();

    MaxSum total{-FLT_MAX, 0.f};
    if (warp_id == 0) {
        MaxSum w{
            (lane < NUM_WARPS) ? warp_max[lane] : -FLT_MAX,
            (lane < NUM_WARPS) ? warp_sum[lane] : 0.f
        };
        total = WarpReduceMaxSum(w);
        if (lane == 0) {
            warp_max[0] = total.max_val;
            warp_sum[0] = total.sum_val;
        }
    }
    __syncthreads();

    const float row_max = warp_max[0];
    const float inv_sum = 1.f / warp_sum[0];

    if (vec_ok) {
        const int vec_count = row_size >> 2;
        const auto* in_vec = reinterpret_cast<const float4*>(row_in);
        auto* out_vec = reinterpret_cast<float4*>(row_out);

        for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
            float4 v = in_vec[i];
            out_vec[i] = make_float4(
                __expf(v.x - row_max) * inv_sum,
                __expf(v.y - row_max) * inv_sum,
                __expf(v.z - row_max) * inv_sum,
                __expf(v.w - row_max) * inv_sum
            );
        }
    } else {
        for (int i = tid; i < row_size; i += BLOCK_SIZE) {
            row_out[i] = __expf(__ldg(row_in + i) - row_max) * inv_sum;
        }
    }
}

struct SoftmaxWorkspace {
    float* dInput = nullptr;
    float* dOutput = nullptr;
    float* hPinned = nullptr;

    std::size_t capacityBytes = 0;
    int configuredSmemBytes = 0;
    int maxSharedMemPerBlock = 48 * 1024;
    cudaStream_t stream = nullptr;

    SoftmaxWorkspace() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        int device = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
            int smem = 0;
            if (cudaDeviceGetAttribute(
                    &smem,
                    cudaDevAttrMaxSharedMemoryPerBlockOptin,
                    device
                ) == cudaSuccess && smem > 0) {
                maxSharedMemPerBlock = smem;
            }
        }
    }

    ~SoftmaxWorkspace() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (dInput) cudaFree(dInput);
        if (dOutput) cudaFree(dOutput);
        if (hPinned) cudaFreeHost(hPinned);
    }

    SoftmaxWorkspace(const SoftmaxWorkspace&) = delete;
    SoftmaxWorkspace& operator=(const SoftmaxWorkspace&) = delete;

    void EnsureCapacity(std::size_t bytes) {
        if (bytes <= capacityBytes) {
            return;
        }

        if (dInput) { cudaFree(dInput); dInput = nullptr; }
        if (dOutput) { cudaFree(dOutput); dOutput = nullptr; }
        if (hPinned) { cudaFreeHost(hPinned); hPinned = nullptr; }
        capacityBytes = 0;

        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dInput), bytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dOutput), bytes));
        CUDA_CHECK(cudaHostAlloc(
            reinterpret_cast<void**>(&hPinned),
            bytes,
            cudaHostAllocDefault
        ));

        capacityBytes = bytes;
    }
};

SoftmaxWorkspace& GetWorkspace() {
    static SoftmaxWorkspace ws;
    return ws;
}

} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0 || input.empty() ||
        (input.size() % static_cast<std::size_t>(row_count)) != 0) {
        throw std::invalid_argument("Invalid input size or row_count");
    }

    const std::size_t total_count = input.size();
    const int row_size = static_cast<int>(total_count / static_cast<std::size_t>(row_count));
    const std::size_t bytes = total_count * sizeof(float);

    SoftmaxWorkspace& ws = GetWorkspace();
    ws.EnsureCapacity(bytes);

    CUDA_CHECK(cudaMemcpyAsync(
        ws.dInput,
        input.data(),
        bytes,
        cudaMemcpyHostToDevice,
        ws.stream
    ));

    const std::size_t warp_buf_bytes = static_cast<std::size_t>(NUM_WARPS) * sizeof(float);
    const std::size_t row_buf_bytes = static_cast<std::size_t>(row_size) * sizeof(float);
    const std::size_t smem_budget = static_cast<std::size_t>(ws.maxSharedMemPerBlock);

    if (row_size <= 8192 && warp_buf_bytes + row_buf_bytes <= smem_budget / 2) {
        const int smem_bytes = static_cast<int>(warp_buf_bytes + row_buf_bytes);
        if (smem_bytes > ws.configuredSmemBytes) {
            CUDA_CHECK(cudaFuncSetAttribute(
                SoftmaxCachedSmemKernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                smem_bytes
            ));
            ws.configuredSmemBytes = smem_bytes;
        }

        SoftmaxCachedSmemKernel<<<row_count, BLOCK_SIZE, smem_bytes, ws.stream>>>(
            ws.dInput,
            ws.dOutput,
            row_size
        );
    } else {
        SoftmaxOnlineKernel<<<row_count, BLOCK_SIZE, 0, ws.stream>>>(
            ws.dInput,
            ws.dOutput,
            row_size
        );
    }

    CUDA_CHECK(cudaGetLastError());

    std::vector<float> output(total_count);

    CUDA_CHECK(cudaMemcpyAsync(
        ws.hPinned,
        ws.dOutput,
        bytes,
        cudaMemcpyDeviceToHost,
        ws.stream
    ));

    CUDA_CHECK(cudaStreamSynchronize(ws.stream));

    std::memcpy(output.data(), ws.hPinned, bytes);

    return output;
}

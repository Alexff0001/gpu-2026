#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>

namespace {

constexpr unsigned kFullMask = 0xffffffffu;

// Short rows (<= 1024): one warp per row, the row lives in registers.
constexpr int kRowsPerWarpBlock = 4;
constexpr int kMaxWarpCols = 1024;

// Long rows: one block per row.
constexpr int kRowBlockThreads = 512;
constexpr int kMaxSharedCols = 8192;  // 32 KB of shared memory per row

__device__ __forceinline__ float WarpAllMax(float v) {
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, step));
    }
    return v;
}

__device__ __forceinline__ float WarpAllSum(float v) {
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, step);
    }
    return v;
}

// Block-wide reduction; every thread receives the result (butterfly shuffles).
template <bool kIsMax>
__device__ __forceinline__ float BlockAllReduce(float v, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    v = kIsMax ? WarpAllMax(v) : WarpAllSum(v);
    if (lane == 0) {
        scratch[warp] = v;
    }
    __syncthreads();

    const float neutral = kIsMax ? -FLT_MAX : 0.0f;
    v = (lane < static_cast<int>(blockDim.x >> 5)) ? scratch[lane] : neutral;
    v = kIsMax ? WarpAllMax(v) : WarpAllSum(v);
    __syncthreads();  // scratch may be reused right after
    return v;
}

// kPerLane values of a row are kept by each lane in registers. Works in place.
template <int kPerLane>
__global__ void SoftmaxWarpKernel(float* data, int rows, int cols) {
    const int row = blockIdx.x * kRowsPerWarpBlock + (threadIdx.x >> 5);
    if (row >= rows) {
        return;  // the whole warp leaves together
    }
    const int lane = threadIdx.x & 31;
    float* line = data + static_cast<std::size_t>(row) * cols;

    float vals[kPerLane];
    float row_max = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
        const int col = lane + 32 * k;
        vals[k] = (col < cols) ? line[col] : -FLT_MAX;
        row_max = fmaxf(row_max, vals[k]);
    }
    row_max = WarpAllMax(row_max);

    float row_sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
        const int col = lane + 32 * k;
        vals[k] = (col < cols) ? __expf(vals[k] - row_max) : 0.0f;
        row_sum += vals[k];
    }
    const float scale = 1.0f / WarpAllSum(row_sum);

#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
        const int col = lane + 32 * k;
        if (col < cols) {
            line[col] = vals[k] * scale;
        }
    }
}

// Row is read from global memory once and cached in shared memory (float4 access).
__global__ void SoftmaxSharedKernel(float* data, int cols) {
    extern __shared__ float4 cache[];
    __shared__ float scratch[32];

    float4* line = reinterpret_cast<float4*>(data + static_cast<std::size_t>(blockIdx.x) * cols);
    const int vec_count = cols >> 2;

    float local_max = -FLT_MAX;
    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        const float4 x = line[i];
        cache[i] = x;
        local_max = fmaxf(local_max, fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)));
    }
    const float row_max = BlockAllReduce<true>(local_max, scratch);

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        float4 x = cache[i];
        x.x = __expf(x.x - row_max);
        x.y = __expf(x.y - row_max);
        x.z = __expf(x.z - row_max);
        x.w = __expf(x.w - row_max);
        cache[i] = x;
        local_sum += (x.x + x.y) + (x.z + x.w);
    }
    const float scale = 1.0f / BlockAllReduce<false>(local_sum, scratch);

    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        float4 x = cache[i];
        x.x *= scale;
        x.y *= scale;
        x.z *= scale;
        x.w *= scale;
        line[i] = x;
    }
}

// Rows too long for shared memory: online softmax (max and sum in one pass).
__global__ void SoftmaxOnlineKernel(float* data, int cols) {
    __shared__ float scratch[32];

    float4* line = reinterpret_cast<float4*>(data + static_cast<std::size_t>(blockIdx.x) * cols);
    const int vec_count = cols >> 2;

    float run_max = -FLT_MAX;
    float run_sum = 0.0f;
    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        const float4 x = line[i];
        const float chunk_max = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
        if (chunk_max > run_max) {
            run_sum *= __expf(run_max - chunk_max);
            run_max = chunk_max;
        }
        run_sum += __expf(x.x - run_max) + __expf(x.y - run_max) +
                   __expf(x.z - run_max) + __expf(x.w - run_max);
    }

    const float row_max = BlockAllReduce<true>(run_max, scratch);
    run_sum *= __expf(run_max - row_max);
    const float scale = 1.0f / BlockAllReduce<false>(run_sum, scratch);

    for (int i = threadIdx.x; i < vec_count; i += blockDim.x) {
        float4 x = line[i];
        x.x = __expf(x.x - row_max) * scale;
        x.y = __expf(x.y - row_max) * scale;
        x.z = __expf(x.z - row_max) * scale;
        x.w = __expf(x.w - row_max) * scale;
        line[i] = x;
    }
}

struct DeviceState {
    cudaStream_t stream = nullptr;
    float* buffer = nullptr;  // single buffer: all kernels work in place
    std::size_t capacity = 0;
};

DeviceState& State() {
    static DeviceState state;
    if (state.stream == nullptr) {
        cudaStreamCreateWithFlags(&state.stream, cudaStreamNonBlocking);
    }
    return state;
}

float* Reserve(DeviceState& state, std::size_t count) {
    if (count > state.capacity) {
        if (state.buffer != nullptr) {
            cudaFree(state.buffer);
        }
        cudaMalloc(reinterpret_cast<void**>(&state.buffer), count * sizeof(float));
        state.capacity = count;
    }
    return state.buffer;
}

template <int kPerLane>
void LaunchWarpKernel(float* data, int rows, int cols, cudaStream_t stream) {
    const int blocks = (rows + kRowsPerWarpBlock - 1) / kRowsPerWarpBlock;
    SoftmaxWarpKernel<kPerLane><<<blocks, kRowsPerWarpBlock * 32, 0, stream>>>(data, rows, cols);
}

void LaunchSoftmax(float* data, int rows, int cols, cudaStream_t stream) {
    if (cols <= kMaxWarpCols) {
        const int per_lane = (cols + 31) / 32;
        if (per_lane <= 1) {
            LaunchWarpKernel<1>(data, rows, cols, stream);
        } else if (per_lane <= 2) {
            LaunchWarpKernel<2>(data, rows, cols, stream);
        } else if (per_lane <= 4) {
            LaunchWarpKernel<4>(data, rows, cols, stream);
        } else if (per_lane <= 8) {
            LaunchWarpKernel<8>(data, rows, cols, stream);
        } else if (per_lane <= 16) {
            LaunchWarpKernel<16>(data, rows, cols, stream);
        } else {
            LaunchWarpKernel<32>(data, rows, cols, stream);
        }
    } else if (cols <= kMaxSharedCols) {
        // cols is a power of two > 1024, so it is divisible by 4
        const std::size_t shared_bytes = static_cast<std::size_t>(cols) * sizeof(float);
        SoftmaxSharedKernel<<<rows, kRowBlockThreads, shared_bytes, stream>>>(data, cols);
    } else {
        SoftmaxOnlineKernel<<<rows, kRowBlockThreads, 0, stream>>>(data, cols);
    }
}

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty() || row_count <= 0) {
        return {};
    }

    const std::size_t total = input.size();
    const int cols = static_cast<int>(total / static_cast<std::size_t>(row_count));
    const std::size_t bytes = total * sizeof(float);

    DeviceState& state = State();
    float* dev = Reserve(state, total);

    cudaMemcpyAsync(dev, input.data(), bytes, cudaMemcpyHostToDevice, state.stream);
    LaunchSoftmax(dev, row_count, cols, state.stream);

    // Host memory is allocated while the kernel is running.
    std::vector<float> output(total);

    cudaMemcpyAsync(output.data(), dev, bytes, cudaMemcpyDeviceToHost, state.stream);
    cudaStreamSynchronize(state.stream);
    return output;
}

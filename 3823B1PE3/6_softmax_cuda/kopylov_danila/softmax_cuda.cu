#include "softmax_cuda.h"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include <thread>

namespace {

__device__ __forceinline__ void OnlineUpdate(float& m, float& s, float x) {
    if (x > m) {
        s = (s > 0.0f ? s * expf(m - x) : 0.0f) + 1.0f;
        m = x;
    } else {
        s += expf(x - m);
    }
}

__device__ __forceinline__ void WarpReduceOnline(float& m, float& s, int start_offset) {
    for (int offset = start_offset; offset > 0; offset >>= 1) {
        const float om = __shfl_down_sync(0xffffffffu, m, offset);
        const float os = __shfl_down_sync(0xffffffffu, s, offset);
        const float nm = fmaxf(m, om);
        const float ns = (s > 0.0f ? s * expf(m - nm) : 0.0f) +
                         (os > 0.0f ? os * expf(om - nm) : 0.0f);
        m = nm;
        s = ns;
    }
}

__global__ void SoftmaxKernel(float* data, int row_size) {
    __shared__ float smax[16];
    __shared__ float ssum[16];

    float* row = data + static_cast<size_t>(blockIdx.x) * row_size;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float local_max = -FLT_MAX;
    float local_sum = 0.0f;

    if (row_size >= 4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int n4 = row_size >> 2;
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = row4[i];
            OnlineUpdate(local_max, local_sum, v.x);
            OnlineUpdate(local_max, local_sum, v.y);
            OnlineUpdate(local_max, local_sum, v.z);
            OnlineUpdate(local_max, local_sum, v.w);
        }
    } else {
        for (int i = tid; i < row_size; i += blockDim.x) {
            OnlineUpdate(local_max, local_sum, row[i]);
        }
    }

    WarpReduceOnline(local_max, local_sum, 16);
    if (lane == 0) {
        smax[warp] = local_max;
        ssum[warp] = local_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float m = (lane < 16) ? smax[lane] : -FLT_MAX;
        float s = (lane < 16) ? ssum[lane] : 0.0f;
        WarpReduceOnline(m, s, 8);
        if (lane == 0) {
            smax[0] = m;
            ssum[0] = s;
        }
    }
    __syncthreads();

    const float rmax = smax[0];
    const float inv_sum = 1.0f / ssum[0];

    if (row_size >= 4) {
        float4* row4 = reinterpret_cast<float4*>(row);
        const int n4 = row_size >> 2;
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = row4[i];
            v.x = expf(v.x - rmax) * inv_sum;
            v.y = expf(v.y - rmax) * inv_sum;
            v.z = expf(v.z - rmax) * inv_sum;
            v.w = expf(v.w - rmax) * inv_sum;
            row4[i] = v;
        }
    } else {
        for (int i = tid; i < row_size; i += blockDim.x) {
            row[i] = expf(row[i] - rmax) * inv_sum;
        }
    }
}

struct SoftmaxCudaState {
    float* d_buf = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;

    void Ensure(size_t n) {
        if (stream == nullptr) {
            cudaStreamCreate(&stream);
        }
        if (n > capacity) {
            if (d_buf != nullptr) cudaFree(d_buf);
            cudaMalloc(&d_buf, n * sizeof(float));
            capacity = n;
        }
    }
};

}

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty() || row_count <= 0) {
        return {};
    }

    static SoftmaxCudaState state;
    const size_t n = input.size();
    const size_t bytes = n * sizeof(float);
    const int row_size = static_cast<int>(n / static_cast<size_t>(row_count));
    state.Ensure(n);

    std::vector<float> result;
    if (n >= 65536) {
        std::thread alloc_thread([&]() { result.resize(n); });
        cudaMemcpyAsync(state.d_buf, input.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        SoftmaxKernel<<<row_count, 512, 0, state.stream>>>(state.d_buf, row_size);
        alloc_thread.join();
    } else {
        cudaMemcpyAsync(state.d_buf, input.data(), bytes, cudaMemcpyHostToDevice, state.stream);
        SoftmaxKernel<<<row_count, 512, 0, state.stream>>>(state.d_buf, row_size);
        result.resize(n);
    }

    cudaMemcpyAsync(result.data(), state.d_buf, bytes, cudaMemcpyDeviceToHost, state.stream);
    cudaStreamSynchronize(state.stream);

    return result;
}

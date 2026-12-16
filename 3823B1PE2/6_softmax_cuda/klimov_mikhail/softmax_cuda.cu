#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",               \
                         cudaGetErrorString(err_), __FILE__, __LINE__);    \
            std::abort();                                                  \
        }                                                                  \
    } while (0)

namespace {

constexpr std::size_t kChunkElems = std::size_t{1} << 22;  // 16 MB chunks
constexpr int kStreams = 3;
constexpr int kDrainers = 3;
constexpr int kMaxThreads = 512;
constexpr int kVec = 8;  // float4 per thread: row up to 512 * 8 * 4 = 16384

__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float BlockMax(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = WarpMax(v);
    if (lane == 0) {
        sh[warp] = v;
    }
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    v = threadIdx.x < warps ? sh[threadIdx.x] : -INFINITY;
    if (warp == 0) {
        v = WarpMax(v);
    }
    if (threadIdx.x == 0) {
        sh[0] = v;
    }
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

__device__ __forceinline__ float BlockSum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = WarpSum(v);
    if (lane == 0) {
        sh[warp] = v;
    }
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    v = threadIdx.x < warps ? sh[threadIdx.x] : 0.0f;
    if (warp == 0) {
        v = WarpSum(v);
    }
    if (threadIdx.x == 0) {
        sh[0] = v;
    }
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

// One block per row, the whole row is cached in registers (float4), so global
// memory is read once and written once.
__global__ void __launch_bounds__(kMaxThreads)
SoftmaxCached(const float* __restrict__ in, float* __restrict__ out, int row4) {
    __shared__ float sh[32];
    const float4* src = reinterpret_cast<const float4*>(in) +
                        static_cast<std::size_t>(blockIdx.x) * row4;
    float4* dst = reinterpret_cast<float4*>(out) +
                  static_cast<std::size_t>(blockIdx.x) * row4;

    float4 v[kVec];
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
        const int idx = threadIdx.x + j * blockDim.x;
        if (idx < row4) {
            v[j] = __ldg(src + idx);
            m = fmaxf(m, fmaxf(fmaxf(v[j].x, v[j].y), fmaxf(v[j].z, v[j].w)));
        }
    }
    m = BlockMax(m, sh);

    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
        const int idx = threadIdx.x + j * blockDim.x;
        if (idx < row4) {
            v[j].x = __expf(v[j].x - m);
            v[j].y = __expf(v[j].y - m);
            v[j].z = __expf(v[j].z - m);
            v[j].w = __expf(v[j].w - m);
            s += (v[j].x + v[j].y) + (v[j].z + v[j].w);
        }
    }
    const float inv = 1.0f / BlockSum(s, sh);

#pragma unroll
    for (int j = 0; j < kVec; ++j) {
        const int idx = threadIdx.x + j * blockDim.x;
        if (idx < row4) {
            dst[idx] = make_float4(v[j].x * inv, v[j].y * inv,
                                   v[j].z * inv, v[j].w * inv);
        }
    }
}

// Generic online-softmax for rows that do not fit the register-cached path.
__global__ void SoftmaxGeneric(const float* __restrict__ in,
                               float* __restrict__ out,
                               int row_size) {
    __shared__ float sh[32];
    const float* src = in + static_cast<std::size_t>(blockIdx.x) * row_size;
    float* dst = out + static_cast<std::size_t>(blockIdx.x) * row_size;

    float m = -INFINITY;
    float s = 0.0f;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        const float x = src[i];
        if (x > m) {
            s = s * __expf(m - x) + 1.0f;
            m = x;
        } else {
            s += __expf(x - m);
        }
    }
    const float row_max = BlockMax(m, sh);
    const float part = (s > 0.0f) ? s * __expf(m - row_max) : 0.0f;
    const float inv = 1.0f / BlockSum(part, sh);
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        dst[i] = __expf(src[i] - row_max) * inv;
    }
}

void LaunchSoftmax(const float* in, float* out, int rows, int row_size, cudaStream_t stream) {
    if ((row_size % 4) == 0 && row_size / 4 <= kMaxThreads * kVec) {
        const int row4 = row_size / 4;
        int threads = (row4 + kVec - 1) / kVec;
        threads = ((threads + 31) / 32) * 32;
        if (threads > kMaxThreads) threads = kMaxThreads;
        if (threads < 32) threads = 32;
        SoftmaxCached<<<rows, threads, 0, stream>>>(in, out, row4);
    } else {
        int threads = ((row_size + 31) / 32) * 32;
        if (threads > kMaxThreads) threads = kMaxThreads;
        if (threads < 32) threads = 32;
        SoftmaxGeneric<<<rows, threads, 0, stream>>>(in, out, row_size);
    }
    CUDA_CHECK(cudaGetLastError());
}

struct Pipeline {
    std::size_t capacity = 0;
    float* d_in = nullptr;
    float* d_out = nullptr;
    float* h_in = nullptr;   // pinned
    float* h_out = nullptr;  // pinned
    cudaStream_t streams[kStreams] = {};
    std::vector<cudaEvent_t> done;
    bool initialized = false;

    void Ensure(std::size_t n, std::size_t chunks) {
        if (!initialized) {
            for (int i = 0; i < kStreams; ++i) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
            }
            initialized = true;
        }
        if (n > capacity) {
            if (capacity > 0) {
                CUDA_CHECK(cudaFree(d_in));
                CUDA_CHECK(cudaFree(d_out));
                CUDA_CHECK(cudaFreeHost(h_in));
                CUDA_CHECK(cudaFreeHost(h_out));
            }
            CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
            CUDA_CHECK(cudaMallocHost(&h_in, n * sizeof(float)));
            CUDA_CHECK(cudaMallocHost(&h_out, n * sizeof(float)));
            capacity = n;
        }
        while (done.size() < chunks) {
            cudaEvent_t event = nullptr;
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            done.push_back(event);
        }
    }
};

Pipeline& GetPipeline() {
    static Pipeline* pipeline = new Pipeline();
    return *pipeline;
}

#if defined(__GLIBC__)
[[maybe_unused]] const bool kHeapTuned = [] {
    mallopt(M_MMAP_MAX, 0);
    mallopt(M_TRIM_THRESHOLD, -1);
    return true;
}();
#endif

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    const std::size_t n = input.size();
    if (n == 0 || row_count <= 0) {
        return std::vector<float>(n);
    }
    const std::size_t row_size = n / static_cast<std::size_t>(row_count);
    if (row_size == 0 || row_size > 0x7fffffffULL) {
        return std::vector<float>(n);
    }

    std::size_t chunk_rows = kChunkElems / row_size;
    if (chunk_rows < 1) chunk_rows = 1;
    if (chunk_rows > static_cast<std::size_t>(row_count)) {
        chunk_rows = static_cast<std::size_t>(row_count);
    }
    const std::size_t chunks =
        (static_cast<std::size_t>(row_count) + chunk_rows - 1) / chunk_rows;

    Pipeline& st = GetPipeline();
    st.Ensure(n, chunks);
    std::atomic<std::size_t> issued{0};

    std::thread feeder([&] {
        for (std::size_t c = 0; c < chunks; ++c) {
            const std::size_t row0 = c * chunk_rows;
            const std::size_t rows =
                (static_cast<std::size_t>(row_count) - row0 < chunk_rows)
                    ? (static_cast<std::size_t>(row_count) - row0)
                    : chunk_rows;
            const std::size_t off = row0 * row_size;
            const std::size_t bytes = rows * row_size * sizeof(float);
            cudaStream_t stream = st.streams[c % kStreams];

            std::memcpy(st.h_in + off, input.data() + off, bytes);
            CUDA_CHECK(cudaMemcpyAsync(st.d_in + off, st.h_in + off, bytes,
                                       cudaMemcpyHostToDevice, stream));
            LaunchSoftmax(st.d_in + off, st.d_out + off,
                          static_cast<int>(rows), static_cast<int>(row_size), stream);
            CUDA_CHECK(cudaMemcpyAsync(st.h_out + off, st.d_out + off, bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(st.done[c], stream));
            issued.store(c + 1, std::memory_order_release);
        }
    });

    std::vector<float> output(n);

    auto drain = [&](std::size_t first) {
        for (std::size_t c = first; c < chunks; c += kDrainers) {
            while (issued.load(std::memory_order_acquire) <= c) {
                std::this_thread::yield();
            }
            CUDA_CHECK(cudaEventSynchronize(st.done[c]));
            const std::size_t row0 = c * chunk_rows;
            const std::size_t rows =
                (static_cast<std::size_t>(row_count) - row0 < chunk_rows)
                    ? (static_cast<std::size_t>(row_count) - row0)
                    : chunk_rows;
            const std::size_t off = row0 * row_size;
            std::memcpy(output.data() + off, st.h_out + off,
                        rows * row_size * sizeof(float));
        }
    };

    std::thread helpers[kDrainers - 1];
    for (int t = 1; t < kDrainers; ++t) {
        helpers[t - 1] = std::thread(drain, static_cast<std::size_t>(t));
    }
    drain(0);
    for (auto& helper : helpers) {
        helper.join();
    }
    feeder.join();
    return output;
}

#include "gelu_cuda.h"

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

constexpr std::size_t kChunk = std::size_t{1} << 22;  // 4M floats = 16 MB
constexpr int kStreams = 3;
constexpr int kBlock = 256;
constexpr int kDrainers = 3;

// GELU(x) = x / (1 + exp(-x * (k0 + k1 * x^2)))
__device__ __forceinline__ float GeluScalar(float x) {
    const float u2 = x * (1.5957691216057308f + 0.0713548162726009f * x * x);
    return __fdividef(x, 1.0f + __expf(-u2));
}

__global__ void GeluKernel(const float* __restrict__ in,
                           float* __restrict__ out,
                           std::size_t n) {
    const std::size_t n4 = n >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n4; i += stride) {
        float4 v = __ldg(in4 + i);
        v.x = GeluScalar(v.x);
        v.y = GeluScalar(v.y);
        v.z = GeluScalar(v.z);
        v.w = GeluScalar(v.w);
        out4[i] = v;
    }

    // Tail when n is not divisible by 4.
    if (blockIdx.x == 0) {
        const std::size_t tail = (n4 << 2) + threadIdx.x;
        if (tail < n) {
            out[tail] = GeluScalar(in[tail]);
        }
    }
}

// Persistent device/pinned buffers and streams, created once and reused.
struct Pipeline {
    std::size_t capacity = 0;
    float* d_in = nullptr;
    float* d_out = nullptr;
    float* h_in = nullptr;   // pinned
    float* h_out = nullptr;  // pinned
    cudaStream_t streams[kStreams] = {};
    std::vector<cudaEvent_t> done;
    int max_blocks = 0;
    bool initialized = false;

    void Ensure(std::size_t n) {
        if (!initialized) {
            int device = 0;
            int sms = 0;
            CUDA_CHECK(cudaGetDevice(&device));
            CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
            max_blocks = sms > 0 ? sms * 16 : 256;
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
        const std::size_t chunks = (n + kChunk - 1) / kChunk;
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

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const std::size_t n = input.size();
    if (n == 0) {
        return {};
    }

    Pipeline& st = GetPipeline();
    st.Ensure(n);
    const std::size_t chunks = (n + kChunk - 1) / kChunk;
    std::atomic<std::size_t> issued{0};

    // Feeder: host -> pinned -> GPU -> kernel -> pinned, chunk by chunk over
    // several streams so transfers and compute overlap.
    std::thread feeder([&] {
        for (std::size_t c = 0; c < chunks; ++c) {
            const std::size_t off = c * kChunk;
            const std::size_t len = (n - off < kChunk) ? (n - off) : kChunk;
            const std::size_t bytes = len * sizeof(float);
            cudaStream_t stream = st.streams[c % kStreams];

            std::memcpy(st.h_in + off, input.data() + off, bytes);
            CUDA_CHECK(cudaMemcpyAsync(st.d_in + off, st.h_in + off, bytes,
                                       cudaMemcpyHostToDevice, stream));

            std::size_t blocks = (((len + 3) / 4) + kBlock - 1) / kBlock;
            if (blocks == 0) blocks = 1;
            if (blocks > static_cast<std::size_t>(st.max_blocks)) {
                blocks = static_cast<std::size_t>(st.max_blocks);
            }
            GeluKernel<<<static_cast<unsigned>(blocks), kBlock, 0, stream>>>(
                st.d_in + off, st.d_out + off, len);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemcpyAsync(st.h_out + off, st.d_out + off, bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(st.done[c], stream));
            issued.store(c + 1, std::memory_order_release);
        }
    });

    // Zero-initializing the 512 MB result vector runs on the main thread while
    // the feeder works; drain threads copy finished chunks into it.
    std::vector<float> output(n);

    auto drain = [&](std::size_t first) {
        for (std::size_t c = first; c < chunks; c += kDrainers) {
            while (issued.load(std::memory_order_acquire) <= c) {
                std::this_thread::yield();
            }
            CUDA_CHECK(cudaEventSynchronize(st.done[c]));
            const std::size_t off = c * kChunk;
            const std::size_t len = (n - off < kChunk) ? (n - off) : kChunk;
            std::memcpy(output.data() + off, st.h_out + off, len * sizeof(float));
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

#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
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

constexpr int kStrips = 4;

// Naive-but-fast variant for n divisible by 128:
// each thread computes an 8 x 4 tile of C. A is read with vector loads into
// registers and reused across the 4 columns, B is read as float4 columns that
// are coalesced across the warp. No shared memory is used.
__global__ void NaiveGemmTiled(const float* __restrict__ a,
                               const float4* __restrict__ b4,
                               float4* __restrict__ c4,
                               int n) {
    const int col4 = blockIdx.x * 32 + threadIdx.x;
    const int row = (blockIdx.y * 4 + threadIdx.y) * 8;
    const int stride4 = n >> 2;

    float4 acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int k = 0; k < n; k += 4) {
        float4 rhs[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            rhs[t] = __ldg(b4 + static_cast<std::size_t>(k + t) * stride4 + col4);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 av = *reinterpret_cast<const float4*>(
                a + static_cast<std::size_t>(row + r) * n + k);
            const float lhs[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[r].x = fmaf(lhs[t], rhs[t].x, acc[r].x);
                acc[r].y = fmaf(lhs[t], rhs[t].y, acc[r].y);
                acc[r].z = fmaf(lhs[t], rhs[t].z, acc[r].z);
                acc[r].w = fmaf(lhs[t], rhs[t].w, acc[r].w);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        c4[static_cast<std::size_t>(row + r) * stride4 + col4] = acc[r];
    }
}

// Direct one-element-per-thread fallback for tiny / irregular sizes.
__global__ void NaiveGemmSmall(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c,
                               int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) {
        return;
    }
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[static_cast<std::size_t>(row) * n + k],
                   b[static_cast<std::size_t>(k) * n + col], sum);
    }
    c[static_cast<std::size_t>(row) * n + col] = sum;
}

struct GemmState {
    float* buffers = nullptr;  // [a | b | c]
    std::size_t capacity = 0;
    cudaStream_t streams[kStrips] = {};
    bool initialized = false;

    void Init() {
        if (initialized) {
            return;
        }
        for (int i = 0; i < kStrips; ++i) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        }
        initialized = true;
    }

    void Reserve(std::size_t count) {
        if (count <= capacity) {
            return;
        }
        if (capacity > 0) {
            CUDA_CHECK(cudaFree(buffers));
        }
        CUDA_CHECK(cudaMalloc(&buffers, 3 * count * sizeof(float)));
        capacity = count;
    }
};

GemmState& GetState() {
    static GemmState* state = new GemmState();
    return *state;
}

#if defined(__GLIBC__)
[[maybe_unused]] const bool kHeapTuned = [] {
    mallopt(M_MMAP_MAX, 0);
    mallopt(M_TRIM_THRESHOLD, -1);
    return true;
}();
#endif

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("NaiveGemmCUDA: invalid matrix dimensions");
    }
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (count == 0) {
        return {};
    }

    GemmState& st = GetState();
    st.Init();
    st.Reserve(count);
    float* d_a = st.buffers;
    float* d_b = d_a + count;
    float* d_c = d_b + count;
    const std::size_t bytes = count * sizeof(float);

    if (n < 128 || (n & 127) != 0) {
        std::vector<float> result(count);
        cudaStream_t stream = st.streams[0];
        CUDA_CHECK(cudaMemcpyAsync(d_a, a.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_b, b.data(), bytes, cudaMemcpyHostToDevice, stream));
        const dim3 block(16, 16);
        const dim3 grid((n + 15) / 16, (n + 15) / 16);
        NaiveGemmSmall<<<grid, block, 0, stream>>>(d_a, d_b, d_c, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(result.data(), d_c, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return result;
    }

    const int strips = kStrips;
    const int rows = n / strips;
    const std::size_t strip_elems = static_cast<std::size_t>(rows) * n;
    const std::size_t strip_bytes = strip_elems * sizeof(float);

    // Output vector initialization overlaps the B upload and the first kernels.
    std::vector<float> result;
    std::thread builder([&] { result.resize(count); });

    CUDA_CHECK(cudaMemcpyAsync(d_b, b.data(), bytes, cudaMemcpyHostToDevice, st.streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(st.streams[0]));

    const dim3 block(32, 4);
    const dim3 grid(n / 128, rows / 32);
    for (int p = 0; p < strips; ++p) {
        const std::size_t off = static_cast<std::size_t>(p) * strip_elems;
        cudaStream_t stream = st.streams[p];
        CUDA_CHECK(cudaMemcpyAsync(d_a + off, a.data() + off, strip_bytes,
                                   cudaMemcpyHostToDevice, stream));
        NaiveGemmTiled<<<grid, block, 0, stream>>>(
            d_a + off, reinterpret_cast<const float4*>(d_b),
            reinterpret_cast<float4*>(d_c + off), n);
        CUDA_CHECK(cudaGetLastError());
    }

    builder.join();
    for (int p = 0; p < strips; ++p) {
        const std::size_t off = static_cast<std::size_t>(p) * strip_elems;
        CUDA_CHECK(cudaMemcpyAsync(result.data() + off, d_c + off, strip_bytes,
                                   cudaMemcpyDeviceToHost, st.streams[p]));
    }
    for (int p = 0; p < strips; ++p) {
        CUDA_CHECK(cudaStreamSynchronize(st.streams[p]));
    }
    return result;
}

#include "block_gemm_cuda.h"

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

constexpr int kTile = 128;       // block tile of C (rows x cols)
constexpr int kDepth = 8;        // K slice loaded into shared memory per step
constexpr int kPad = 4;          // padding for the transposed A tile
constexpr int kThreads = 256;    // 16 x 16 threads, each computes 8 x 8 of C
constexpr int kSmallTile = 16;
constexpr int kMaxStrips = 8;

__device__ __forceinline__ float4 Load4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

// Shared-memory tiled SGEMM with double buffering and register blocking.
// A is stored transposed in shared memory (with padding) so both operands are
// read as aligned float4 without bank conflicts.
template <bool kAccumulate>
__global__ void __launch_bounds__(kThreads)
BlockGemmKernel(const float* __restrict__ a,
                const float* __restrict__ b,
                float* __restrict__ c,
                int n,
                int k_begin,
                int k_end) {
    __shared__ __align__(16) float as[2][kDepth][kTile + kPad];
    __shared__ __align__(16) float bs[2][kDepth][kTile];

    const int t = threadIdx.x;
    const int tx = t & 15;
    const int ty = t >> 4;

    const int load_row = t >> 1;         // 0..127, row of A tile
    const int load_col = (t & 1) << 2;   // 0 or 4, k offset inside the slice

    const float* a_tile = a + static_cast<std::size_t>(blockIdx.y * kTile + load_row) * n + load_col;
    const float* b_tile = b + static_cast<std::size_t>(t >> 5) * n + blockIdx.x * kTile + (t & 31) * 4;
    float* c_tile = c + static_cast<std::size_t>(blockIdx.y * kTile) * n + blockIdx.x * kTile;

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (kAccumulate) {
            const int row_in_tile = (i < 4 ? ty * 4 : 64 + ty * 4) + (i & 3);
            const float* row = c_tile + static_cast<std::size_t>(row_in_tile) * n;
            const float4 lo = Load4(row + tx * 4);
            const float4 hi = Load4(row + 64 + tx * 4);
            acc[i][0] = lo.x;
            acc[i][1] = lo.y;
            acc[i][2] = lo.z;
            acc[i][3] = lo.w;
            acc[i][4] = hi.x;
            acc[i][5] = hi.y;
            acc[i][6] = hi.z;
            acc[i][7] = hi.w;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[i][j] = 0.0f;
            }
        }
    }

    float4 next_a = Load4(a_tile + k_begin);
    float4 next_b = Load4(b_tile + static_cast<std::size_t>(k_begin) * n);
    auto store_stage = [&](int stage) {
        as[stage][load_col + 0][load_row] = next_a.x;
        as[stage][load_col + 1][load_row] = next_a.y;
        as[stage][load_col + 2][load_row] = next_a.z;
        as[stage][load_col + 3][load_row] = next_a.w;
        *reinterpret_cast<float4*>(&bs[stage][t >> 5][(t & 31) * 4]) = next_b;
    };
    store_stage(0);
    __syncthreads();

    for (int k0 = k_begin, stage = 0; k0 < k_end; k0 += kDepth, stage ^= 1) {
        const bool has_next = (k0 + kDepth < k_end);
        if (has_next) {
            next_a = Load4(a_tile + k0 + kDepth);
            next_b = Load4(b_tile + static_cast<std::size_t>(k0 + kDepth) * n);
        }
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
            const float4 a0 = Load4(&as[stage][k][ty * 4]);
            const float4 a1 = Load4(&as[stage][k][64 + ty * 4]);
            const float4 b0 = Load4(&bs[stage][k][tx * 4]);
            const float4 b1 = Load4(&bs[stage][k][64 + tx * 4]);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
                }
            }
        }
        if (has_next) {
            store_stage(stage ^ 1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row_in_tile = (i < 4 ? ty * 4 : 64 + ty * 4) + (i & 3);
        float* row = c_tile + static_cast<std::size_t>(row_in_tile) * n;
        *reinterpret_cast<float4*>(row + tx * 4) =
            make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        *reinterpret_cast<float4*>(row + 64 + tx * 4) =
            make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    }
}

__global__ void BlockGemmSmall(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c,
                               int n) {
    __shared__ float as[kSmallTile][kSmallTile];
    __shared__ float bs[kSmallTile][kSmallTile];

    const int row = blockIdx.y * kSmallTile + threadIdx.y;
    const int col = blockIdx.x * kSmallTile + threadIdx.x;
    float sum = 0.0f;

    for (int k0 = 0; k0 < n; k0 += kSmallTile) {
        const int ka = k0 + threadIdx.x;
        const int kb = k0 + threadIdx.y;
        as[threadIdx.y][threadIdx.x] =
            (row < n && ka < n) ? a[static_cast<std::size_t>(row) * n + ka] : 0.0f;
        bs[threadIdx.y][threadIdx.x] =
            (kb < n && col < n) ? b[static_cast<std::size_t>(kb) * n + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kSmallTile; ++k) {
            sum = fmaf(as[threadIdx.y][k], bs[k][threadIdx.x], sum);
        }
        __syncthreads();
    }
    if (row < n && col < n) {
        c[static_cast<std::size_t>(row) * n + col] = sum;
    }
}

struct Context {
    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;
    std::size_t capacity = 0;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t streams[kMaxStrips] = {};
    cudaEvent_t a_ready[kMaxStrips] = {};
    bool initialized = false;

    void Init() {
        if (initialized) {
            return;
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        for (int i = 0; i < kMaxStrips; ++i) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&a_ready[i], cudaEventDisableTiming));
        }
        initialized = true;
    }

    void Reserve(std::size_t count) {
        if (count <= capacity) {
            return;
        }
        if (capacity > 0) {
            CUDA_CHECK(cudaFree(a));
            CUDA_CHECK(cudaFree(b));
            CUDA_CHECK(cudaFree(c));
        }
        CUDA_CHECK(cudaMalloc(&a, count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&b, count * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&c, count * sizeof(float)));
        capacity = count;
    }
};

Context& GetContext() {
    static Context* context = new Context();
    return *context;
}

#if defined(__GLIBC__)
[[maybe_unused]] const bool kHeapTuned = [] {
    mallopt(M_MMAP_MAX, 0);
    mallopt(M_TRIM_THRESHOLD, -1);
    return true;
}();
#endif

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("BlockGemmCUDA: invalid matrix dimensions");
    }
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (count == 0) {
        return {};
    }

    Context& ctx = GetContext();
    ctx.Init();
    ctx.Reserve(count);
    const std::size_t bytes = count * sizeof(float);

    int strips = 0;
    for (int s : {kMaxStrips, 4, 2, 1}) {
        if (n >= kTile && n % (kTile * s) == 0) {
            strips = s;
            break;
        }
    }

    if (strips == 0) {
        std::vector<float> c(count);
        cudaStream_t stream = ctx.streams[0];
        CUDA_CHECK(cudaMemcpyAsync(ctx.a, a.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ctx.b, b.data(), bytes, cudaMemcpyHostToDevice, stream));
        const int blocks = (n + kSmallTile - 1) / kSmallTile;
        BlockGemmSmall<<<dim3(blocks, blocks), dim3(kSmallTile, kSmallTile), 0, stream>>>(
            ctx.a, ctx.b, ctx.c, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(c.data(), ctx.c, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return c;
    }

    const int rows = n / strips;
    const std::size_t strip_elems = static_cast<std::size_t>(rows) * n;
    const std::size_t strip_bytes = strip_elems * sizeof(float);
    const dim3 grid(n / kTile, rows / kTile);

    std::vector<float> c;
    std::thread builder([&] { c.resize(count); });

    // One copy queue feeds all compute streams: B first, then row strips of A.
    CUDA_CHECK(cudaMemcpyAsync(ctx.b, b.data(), bytes, cudaMemcpyHostToDevice, ctx.copy_stream));
    for (int p = 0; p < strips; ++p) {
        const std::size_t off = static_cast<std::size_t>(p) * strip_elems;
        CUDA_CHECK(cudaMemcpyAsync(ctx.a + off, a.data() + off, strip_bytes,
                                   cudaMemcpyHostToDevice, ctx.copy_stream));
        CUDA_CHECK(cudaEventRecord(ctx.a_ready[p], ctx.copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(ctx.streams[p], ctx.a_ready[p], 0));
        BlockGemmKernel<false><<<grid, kThreads, 0, ctx.streams[p]>>>(
            ctx.a + off, ctx.b, ctx.c + off, n, 0, n);
        CUDA_CHECK(cudaGetLastError());
    }

    builder.join();
    for (int p = 0; p < strips; ++p) {
        const std::size_t off = static_cast<std::size_t>(p) * strip_elems;
        CUDA_CHECK(cudaMemcpyAsync(c.data() + off, ctx.c + off, strip_bytes,
                                   cudaMemcpyDeviceToHost, ctx.streams[p]));
    }
    for (int p = 0; p < strips; ++p) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.streams[p]));
    }
    return c;
}

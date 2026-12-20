#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <future>
#include <stdexcept>
#include <unordered_map>

#if defined(__linux__)
#include <cstdint>
#include <sys/mman.h>
#endif

namespace {
std::vector<float> makeOutput(size_t count) {
    std::vector<float> result;
    result.reserve(count);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Advise only whole huge pages inside the allocation, before first touch.
    constexpr std::uintptr_t page = 2u << 20;
    const auto ptr = reinterpret_cast<std::uintptr_t>(result.data());
    const auto begin = (ptr + page - 1) & ~(page - 1);
    const auto end = (ptr + count * sizeof(float)) & ~(page - 1);
    if (end > begin)
        madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
#endif
    result.resize(count);
    return result;
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// Each lane streams one column of B and reuses it for eight rows of A.
__global__ void multiply(const float* a, const float* b, float* c, int n) {
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int row = (blockIdx.y * blockDim.y + threadIdx.y) * 8;
    if (col >= n || row >= n)
        return;
    float acc[8] = {};
    for (int k = 0; k < n; ++k) {
        const float rhs = b[size_t(k) * n + col];
#pragma unroll
        for (int r = 0; r < 8; ++r)
            if (row + r < n)
                acc[r] = fmaf(a[size_t(row + r) * n + k], rhs, acc[r]);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r)
        if (row + r < n)
            c[size_t(row + r) * n + col] = acc[r];
}

// For complete tiles, vector loads feed four columns per lane. All lanes
// share the left-hand coefficients through the read-only cache.
__global__ void multiplyTiles(const float* __restrict__ a, const float4* __restrict__ b, float4* c,
                              int n) {
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int row = (blockIdx.y * 4 + threadIdx.y) * 8;
    const int stride = n / 4;
    float4 sums[8] = {};
    for (int k = 0; k < n; k += 4) {
        float4 rhs[4];
#pragma unroll
        for (int t = 0; t < 4; ++t)
            rhs[t] = b[size_t(k + t) * stride + col];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 av = *reinterpret_cast<const float4*>(a + size_t(row + r) * n + k);
            const float lhs[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                sums[r].x = fmaf(lhs[t], rhs[t].x, sums[r].x);
                sums[r].y = fmaf(lhs[t], rhs[t].y, sums[r].y);
                sums[r].z = fmaf(lhs[t], rhs[t].z, sums[r].z);
                sums[r].w = fmaf(lhs[t], rhs[t].w, sums[r].w);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r)
        c[size_t(row + r) * stride + col] = sums[r];
}

struct Stream {
    cudaStream_t value;
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct Workspace {
    Stream streams[4];
    float* data = nullptr;
    size_t capacity = 0;

    ~Workspace() { cudaFree(data); }

    void reserve(size_t count) {
        if (count <= capacity)
            return;
        float* next = nullptr;
        check(cudaMalloc(&next, count * sizeof(float)));
        cudaFree(data);
        data = next;
        capacity = count;
    }
};
} // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0 || a.size() != size_t(n) * n || b.size() != a.size())
        throw std::invalid_argument("Invalid matrix dimensions");
    const size_t count = a.size();
    if (!count)
        return {};
    int device;
    check(cudaGetDevice(&device));
    thread_local std::unordered_map<int, Workspace> workspaces;
    auto& buf = workspaces[device];
    buf.reserve(3 * count);
    const size_t bytes = count * sizeof(float);
    // Initializing the host result can overlap the upload and kernel.
    auto output = std::async(bytes >= (4u << 20) ? std::launch::async : std::launch::deferred,
                             [size = count] { return makeOutput(size); });
    float* rhs = buf.data + count;
    float* dst = rhs + count;
    auto first = buf.streams[0].value;
    check(cudaMemcpyAsync(rhs, b.data(), bytes, cudaMemcpyHostToDevice, first));
    check(cudaStreamSynchronize(first));
    const int strips = n >= 1024 && n % 256 == 0 ? 4 : 1;
    const int rows = n / strips;
    const size_t elements = size_t(rows) * n;
    std::vector<float> result;
    try {
        for (int part = 0; part < strips; ++part) {
            const size_t offset = part * elements;
            auto stream = buf.streams[part].value;
            check(cudaMemcpyAsync(buf.data + offset, a.data() + offset, elements * sizeof(float),
                                  cudaMemcpyHostToDevice, stream));
            if (n % 128 == 0) {
                multiplyTiles<<<dim3(n / 128, rows / 32), dim3(32, 4), 0, stream>>>(
                    buf.data + offset, reinterpret_cast<const float4*>(rhs),
                    reinterpret_cast<float4*>(dst + offset), n);
            } else {
                multiply<<<dim3((n + 31) / 32, (rows + 31) / 32), dim3(32, 4), 0, stream>>>(
                    buf.data + offset, rhs, dst + offset, n);
            }
            check(cudaGetLastError());
        }
        result = output.get();
        for (int part = 0; part < strips; ++part) {
            const size_t offset = part * elements;
            check(cudaMemcpyAsync(result.data() + offset, dst + offset, elements * sizeof(float),
                                  cudaMemcpyDeviceToHost, buf.streams[part].value));
        }
        for (int part = 0; part < strips; ++part)
            check(cudaStreamSynchronize(buf.streams[part].value));
    } catch (...) {
        for (int part = 0; part < strips; ++part)
            cudaStreamSynchronize(buf.streams[part].value);
        throw;
    }
    return result;
}

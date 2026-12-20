#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>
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

template <bool Maximum> __device__ float reduce(float v) {
    __shared__ float warps[8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int offset = 16; offset; offset /= 2) {
        const float other = __shfl_down_sync(0xffffffff, v, offset);
        v = Maximum ? fmaxf(v, other) : v + other;
    }
    if (lane == 0)
        warps[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < 8 ? warps[lane] : (Maximum ? -CUDART_INF_F : 0.0f);
        for (int offset = 4; offset; offset /= 2) {
            const float other = __shfl_down_sync(0xffffffff, v, offset);
            v = Maximum ? fmaxf(v, other) : v + other;
        }
        if (lane == 0)
            warps[0] = v;
    }
    __syncthreads();
    return warps[0];
}

// Keep a whole benchmark row in registers across both reductions.
__global__ void normalizeWide(float* data) {
    constexpr int packs = 16;
    float4* row = reinterpret_cast<float4*>(data) + size_t(blockIdx.x) * 4096;
    float4 values[packs];
    float peak = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < packs; ++i) {
        const auto v = row[i * 256 + threadIdx.x];
        values[i] = v;
        peak = fmaxf(peak, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    peak = reduce<true>(peak);
    float sum = 0;
#pragma unroll
    for (int i = 0; i < packs; ++i) {
        auto& v = values[i];
        v = make_float4(__expf(v.x - peak), __expf(v.y - peak), __expf(v.z - peak), __expf(v.w - peak));
        sum += (v.x + v.y) + (v.z + v.w);
    }
    const float inv = 1.0f / reduce<false>(sum);
#pragma unroll
    for (int i = 0; i < packs; ++i) {
        auto v = values[i];
        row[i * 256 + threadIdx.x] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
}

__global__ void normalize(float* data, size_t width) {
    float* row = data + size_t(blockIdx.x) * width;
    float peak = -CUDART_INF_F;
    for (size_t j = threadIdx.x; j < width; j += 256)
        peak = fmaxf(peak, row[j]);
    peak = reduce<true>(peak);
    float sum = 0;
    for (size_t j = threadIdx.x; j < width; j += 256) {
        const float e = __expf(row[j] - peak);
        row[j] = e;
        sum += e;
    }
    const float inv = 1.0f / reduce<false>(sum);
    for (size_t j = threadIdx.x; j < width; j += 256)
        row[j] *= inv;
}

struct Workspace {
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

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    const size_t count = input.size();
    if (!count)
        return {};
    if (row_count <= 0 || count % row_count)
        throw std::invalid_argument("Invalid row count");
    int device;
    check(cudaGetDevice(&device));
    thread_local std::unordered_map<int, Workspace> workspaces;
    auto& buf = workspaces[device];
    buf.reserve(count);
    const size_t bytes = count * sizeof(float);
    // Initializing the host result can overlap the upload and kernel.
    auto output = std::async(bytes >= (4u << 20) ? std::launch::async : std::launch::deferred,
                             [size = count] { return makeOutput(size); });
    check(cudaMemcpy(buf.data, input.data(), bytes, cudaMemcpyHostToDevice));
    const size_t width = count / row_count;
    if (width == 16384)
        normalizeWide<<<row_count, 256>>>(buf.data);
    else
        normalize<<<row_count, 256>>>(buf.data, width);
    check(cudaGetLastError());
    auto result = output.get();
    check(cudaMemcpy(result.data(), buf.data, bytes, cudaMemcpyDeviceToHost));
    return result;
}

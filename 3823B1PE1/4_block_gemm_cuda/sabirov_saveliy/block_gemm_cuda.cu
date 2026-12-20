#include "block_gemm_cuda.h"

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

// 256 threads share a 64x64 output tile. Each owns a 4x4 register tile.
__global__ void multiply(const float* a, const float* b, float* c, int n) {
    __shared__ float left[16][65], right[16][64];
    const int x = threadIdx.x, y = threadIdx.y, tid = 16 * y + x;
    const int row = blockIdx.y * 64, col = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int base = 0; base < n; base += 16) {
#pragma unroll
        for (int i = tid; i < 1024; i += 256) {
            const int ar = row + i / 16, ak = base + i % 16;
            const int bk = base + i / 64, bc = col + i % 64;
            left[i % 16][i / 16] = ar < n && ak < n ? a[size_t(ar) * n + ak] : 0;
            right[i / 64][i % 64] = bk < n && bc < n ? b[size_t(bk) * n + bc] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[r][j] = fmaf(left[k][y + 16 * r], right[k][x + 16 * j], acc[r][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
        for (int j = 0; j < 4; ++j)
            if (row + y + r * 16 < n && col + x + j * 16 < n)
                c[size_t(row + y + r * 16) * n + col + x + j * 16] = acc[r][j];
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

std::vector<float> BlockGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n) {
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
            multiply<<<dim3((n + 63) / 64, (rows + 63) / 64), dim3(16, 16), 0, stream>>>(
                buf.data + offset, rhs, dst + offset, n);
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

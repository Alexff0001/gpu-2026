#include "gelu_cuda.h"

#include <cuda_runtime.h>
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

__global__ void activate(float* data, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float x = data[i];
        const float u = 0.7978845608f * x * fmaf(0.044715f, x * x, 1.0f);
        data[i] = 0.5f * x * (1.0f + tanhf(u));
    }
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

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const size_t count = input.size();
    if (!count)
        return {};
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
    activate<<<(count + 255) / 256, 256>>>(buf.data, count);
    check(cudaGetLastError());
    auto result = output.get();
    check(cudaMemcpy(result.data(), buf.data, bytes, cudaMemcpyDeviceToHost));
    return result;
}

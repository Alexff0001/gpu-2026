#include "gemm_cublas.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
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

void checkBlas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS operation failed");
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
    cublasHandle_t handle;
    Workspace() { checkBlas(cublasCreate(&handle)); }

    ~Workspace() {
        cublasDestroy(handle);
        cudaFree(data);
    }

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

std::vector<float> GemmCUBLAS(const std::vector<float>& a, const std::vector<float>& b, int n) {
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
            // Row-major C = A B is column-major C^T = B^T A^T.
            const float one = 1, zero = 0;
            checkBlas(cublasSetStream(buf.handle, stream));
            checkBlas(cublasSgemm(buf.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, rows, n, &one, rhs, n,
                                  buf.data + offset, n, &zero, dst + offset, n));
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

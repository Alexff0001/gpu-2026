#include "naive_gemm_cuda.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>

#ifndef ROWS_PER_THREAD
#define ROWS_PER_THREAD 8
#endif

namespace {

void CheckCUDA(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer {
    float* ptr = nullptr;

    explicit DeviceBuffer(std::size_t bytes) {
        CheckCUDA(cudaMalloc(
            reinterpret_cast<void**>(&ptr), bytes));
    }

    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

__global__ void GemmRows(const float* a, const float* b,
                         float* c, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int first =
        (blockIdx.y * blockDim.y + threadIdx.y) * ROWS_PER_THREAD;

    if (col >= n || first >= n) return;

    float sums[ROWS_PER_THREAD] = {};

    for (int k = 0; k < n; ++k) {
        const float value = b[std::size_t(k) * n + col];

        #pragma unroll
        for (int r = 0; r < ROWS_PER_THREAD; ++r) {
            if (first + r < n) {
                sums[r] = fmaf(
                    a[std::size_t(first + r) * n + k],
                    value, sums[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        if (first + r < n)
            c[std::size_t(first + r) * n + col] = sums[r];
    }
}

}

std::vector<float> NaiveGemmCUDA(
    const std::vector<float>& a,
    const std::vector<float>& b, int n) {

    if (n < 0)
        throw std::invalid_argument("Negative size");

    const std::size_t count = std::size_t(n) * n;
    if (a.size() != count || b.size() != count)
        throw std::invalid_argument("Invalid matrix size");

    if (n == 0) return {};

    const std::size_t bytes = count * sizeof(float);
    DeviceBuffer da(bytes), db(bytes), dc(bytes);

    CheckCUDA(cudaMemcpy(da.ptr, a.data(), bytes,
                         cudaMemcpyHostToDevice));
    CheckCUDA(cudaMemcpy(db.ptr, b.data(), bytes,
                         cudaMemcpyHostToDevice));

    const dim3 threads(32, 8);
    const int rows = 8 * ROWS_PER_THREAD;
    const dim3 blocks((n + 31) / 32, (n + rows - 1) / rows);

    GemmRows<<<blocks, threads>>>(da.ptr, db.ptr, dc.ptr, n);
    CheckCUDA(cudaGetLastError());

    std::vector<float> result(count);
    CheckCUDA(cudaMemcpy(result.data(), dc.ptr, bytes,
                         cudaMemcpyDeviceToHost));
    return result;
}
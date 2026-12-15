#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace {

void CheckCUDA(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&data), bytes),
                  "Allocate matrix buffers");
    }

    ~DeviceBuffer() {
        cudaFree(data);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* data = nullptr;
};

constexpr int rows_per_thread = 4;

__global__ void MultiplyKernel(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c, int n) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int first_row = (blockIdx.y * blockDim.y + threadIdx.y) * rows_per_thread;
    if (column >= n || first_row >= n) {
        return;
    }

    // Reuse each B element for several dot products kept in registers.
    // Neighbouring threads read neighbouring columns of B.
    float sums[rows_per_thread] = {};
    for (int k = 0; k < n; ++k) {
        const float right = b[static_cast<std::size_t>(k) * n + column];
#pragma unroll
        for (int row_offset = 0; row_offset < rows_per_thread; ++row_offset) {
            const int row = first_row + row_offset;
            if (row < n) {
                sums[row_offset] = fmaf(a[static_cast<std::size_t>(row) * n + k],
                                        right, sums[row_offset]);
            }
        }
    }

#pragma unroll
    for (int row_offset = 0; row_offset < rows_per_thread; ++row_offset) {
        const int row = first_row + row_offset;
        if (row < n) {
            c[static_cast<std::size_t>(row) * n + column] = sums[row_offset];
        }
    }
}

} // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                               const std::vector<float>& b,
                               int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix dimension must be nonnegative");
    }
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument("Each matrix must contain n * n elements");
    }
    if (n == 0) {
        return {};
    }

    const std::size_t bytes = count * sizeof(float);
    DeviceBuffer buffer(3 * bytes);
    float* device_a = buffer.data;
    float* device_b = device_a + count;
    float* device_c = device_b + count;
    CheckCUDA(cudaMemcpy(device_a, a.data(), bytes, cudaMemcpyHostToDevice),
              "Copy matrix A");
    CheckCUDA(cudaMemcpy(device_b, b.data(), bytes, cudaMemcpyHostToDevice),
              "Copy matrix B");

    const dim3 threads(32, 4);
    const dim3 blocks((n - 1) / threads.x + 1,
                      (n - 1) / (threads.y * rows_per_thread) + 1);
    MultiplyKernel<<<blocks, threads>>>(device_a, device_b, device_c, n);
    CheckCUDA(cudaGetLastError(), "Matrix multiplication kernel launch");

    std::vector<float> result(count);
    CheckCUDA(cudaMemcpy(result.data(), device_c, bytes, cudaMemcpyDeviceToHost),
              "Copy result matrix");
    return result;
}

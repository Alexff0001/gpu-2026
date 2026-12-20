#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t float_count) : data_(nullptr) {
        CheckCuda(cudaMalloc(reinterpret_cast<void**>(&data_),
                             float_count * sizeof(float)),
                  "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* get() const noexcept {
        return data_;
    }

private:
    float* data_;
};

// One thread calculates one output element. Threads in the same warp
// access neighboring columns of B and write neighboring columns of C.
__global__ void NaiveGemmKernel(const float* a,
                                const float* b,
                                float* c,
                                int n) {
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    if (row >= n || col >= n) {
        return;
    }

    const std::size_t row_offset = static_cast<std::size_t>(row) * n;
    float sum = 0.0f;

    // A[row, k] is reused by all lanes of a warp, while B[k, col]
    // is read contiguously across lanes. No shared memory is used here:
    // this is the naive global-memory implementation
    #pragma unroll 4
    for (int k = 0; k < n; ++k) {
        const float a_value = a[row_offset + static_cast<std::size_t>(k)];
        const float b_value = b[static_cast<std::size_t>(k) * n + col];
        sum = fmaf(a_value, b_value, sum);
    }

    c[row_offset + static_cast<std::size_t>(col)] = sum;
}

} // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        throw std::invalid_argument("Matrix dimension n must be positive");
    }

    const std::size_t side = static_cast<std::size_t>(n);
    const std::size_t max_size = std::numeric_limits<std::size_t>::max();

    // Reserve room for three matrices (A, B and C) in one device allocation.
    if (side > max_size / side ||
        side * side > max_size / (3 * sizeof(float))) {
        throw std::length_error("Matrix is too large");
    }

    const std::size_t element_count = side * side;
    if (a.size() != element_count || b.size() != element_count) {
        throw std::invalid_argument(
            "Input matrices must both contain exactly n*n elements");
    }

    std::vector<float> result(element_count);

    // One allocation for all three device matrices reduces allocation overhead.
    DeviceBuffer device_storage(3 * element_count);
    float* device_a = device_storage.get();
    float* device_b = device_a + element_count;
    float* device_c = device_b + element_count;

    const std::size_t matrix_bytes = element_count * sizeof(float);
    CheckCuda(cudaMemcpy(device_a, a.data(), matrix_bytes,
                         cudaMemcpyHostToDevice),
              "Copy matrix A to device");
    CheckCuda(cudaMemcpy(device_b, b.data(), matrix_bytes,
                         cudaMemcpyHostToDevice),
              "Copy matrix B to device");

    // A warp covers 32 adjacent columns; eight warps form a 32x8 tile
    // of output elements per CUDA block (256 threads in total).
    constexpr unsigned int kTileColumns = 32;
    constexpr unsigned int kTileRows = 8;
    const dim3 block(kTileColumns, kTileRows);
    const dim3 grid(
        (static_cast<unsigned int>(n) + kTileColumns - 1) / kTileColumns,
        (static_cast<unsigned int>(n) + kTileRows - 1) / kTileRows);

    NaiveGemmKernel<<<grid, block>>>(device_a, device_b, device_c, n);
    CheckCuda(cudaGetLastError(), "Launch NaiveGemmKernel");
    CheckCuda(cudaDeviceSynchronize(), "Execute NaiveGemmKernel");

    CheckCuda(cudaMemcpy(result.data(), device_c, matrix_bytes,
                         cudaMemcpyDeviceToHost),
              "Copy result matrix to host");

    return result;
}

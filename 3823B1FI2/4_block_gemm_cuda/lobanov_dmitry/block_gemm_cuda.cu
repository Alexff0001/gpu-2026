#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kTileSize = 16;

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t elementCount) {
        CheckCuda(
            cudaMalloc(reinterpret_cast<void**>(&data_),
                       elementCount * sizeof(float)),
            "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            (void)cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* get() const noexcept {
        return data_;
    }

private:
    float* data_ = nullptr;
};

__global__ void BlockGemmKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ c,
                                int n) {
    // Each CUDA block computes one TILE x TILE fragment of C
    __shared__ float tileA[kTileSize][kTileSize];
    __shared__ float tileB[kTileSize][kTileSize];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int row = blockIdx.y * kTileSize + ty;
    const int col = blockIdx.x * kTileSize + tx;

    float accumulator = 0.0f;

    // Move along the common matrix dimension in TILE-sized steps
    for (int tileStart = 0; tileStart < n; tileStart += kTileSize) {
        const int aCol = tileStart + tx;
        const int bRow = tileStart + ty;

        // Coalesced global loads: adjacent x-threads read adjacent columns
        tileA[ty][tx] = (row < n && aCol < n)
            ? a[row * n + aCol]
            : 0.0f;

        tileB[ty][tx] = (bRow < n && col < n)
            ? b[bRow * n + col]
            : 0.0f;

        __syncthreads();

        // Reuse the loaded tiles to form one dot-product fragment
        #pragma unroll 4
        for (int k = 0; k < kTileSize; ++k) {
            accumulator += tileA[ty][k] * tileB[k][tx];
        }

        // Do not overwrite a tile while another thread is still reading it
        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = accumulator;
    }
}

} // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix size must not be negative");
    }

    if (n == 0) {
        if (!a.empty() || !b.empty()) {
            throw std::invalid_argument(
                "Input matrices must be empty when n is zero");
        }
        return {};
    }

    const std::size_t side = static_cast<std::size_t>(n);
    if (side > std::numeric_limits<std::size_t>::max() / side) {
        throw std::length_error("Matrix size is too large");
    }

    const std::size_t elementCount = side * side;
    if (a.size() != elementCount || b.size() != elementCount) {
        throw std::invalid_argument(
            "Input matrix sizes must both be equal to n * n");
    }

    if (elementCount > std::numeric_limits<std::size_t>::max() /
                           (3 * sizeof(float))) {
        throw std::length_error("Combined device allocation is too large");
    }

    std::vector<float> result(elementCount);

    // Store A, B and C in one device allocation to reduce allocation overhead
    DeviceBuffer deviceStorage(elementCount * 3);
    float* deviceA = deviceStorage.get();
    float* deviceB = deviceA + elementCount;
    float* deviceC = deviceB + elementCount;

    const std::size_t matrixBytes = elementCount * sizeof(float);

    CheckCuda(cudaMemcpy(deviceA, a.data(), matrixBytes,
                         cudaMemcpyHostToDevice),
              "cudaMemcpy A to device");
    CheckCuda(cudaMemcpy(deviceB, b.data(), matrixBytes,
                         cudaMemcpyHostToDevice),
              "cudaMemcpy B to device");

    const dim3 block(kTileSize, kTileSize);
    const unsigned int blocksPerSide = static_cast<unsigned int>(
        (side + kTileSize - 1) / kTileSize);
    const dim3 grid(blocksPerSide, blocksPerSide);

    BlockGemmKernel<<<grid, block>>>(deviceA, deviceB, deviceC, n);
    CheckCuda(cudaGetLastError(), "BlockGemmKernel launch");

    // The device-to-host copy also waits for the kernel in the default stream
    CheckCuda(cudaMemcpy(result.data(), deviceC, matrixBytes,
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy result to host");

    return result;
}

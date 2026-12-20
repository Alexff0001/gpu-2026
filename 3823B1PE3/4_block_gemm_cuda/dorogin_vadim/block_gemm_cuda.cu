#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

using DeviceBuffer = std::unique_ptr<float, decltype(&cudaFree)>;

DeviceBuffer AllocateDevice(std::size_t count) {
    float* buffer = nullptr;
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&buffer), count * sizeof(float)), "cudaMalloc");
    return DeviceBuffer(buffer, &cudaFree);
}

constexpr int kTile = 16;

__global__ void BlockGemmKernel(const float* a, const float* b, float* c, int n) {
    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];
    __shared__ float tile_c[kTile][kTile];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int row = blockIdx.y * kTile + y;
    const int column = blockIdx.x * kTile + x;
    const auto row_start = static_cast<std::size_t>(row) * n;
    tile_c[y][x] = 0.0f;
    for (int base = 0; base < n; base += kTile) {
        tile_a[y][x] = row < n && base + x < n ? a[row_start + base + x] : 0.0f;
        tile_b[y][x] = base + y < n && column < n
            ? b[static_cast<std::size_t>(base + y) * n + column]
            : 0.0f;
        __syncthreads();

        float sum = tile_c[y][x];
        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            sum = fmaf(tile_a[y][k], tile_b[k][x], sum);
        }
        tile_c[y][x] = sum;
        __syncthreads();
    }
    if (row < n && column < n) {
        c[row_start + column] = tile_c[y][x];
    }
}

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix order must be nonnegative");
    }
    const auto count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument("Expected two n by n matrices");
    }
    if (count == 0) {
        return {};
    }

    auto device_a = AllocateDevice(count);
    auto device_b = AllocateDevice(count);
    auto device_c = AllocateDevice(count);
    const auto bytes = count * sizeof(float);
    CheckCuda(cudaMemcpy(device_a.get(), a.data(), bytes, cudaMemcpyHostToDevice), "Copy A to GPU");
    CheckCuda(cudaMemcpy(device_b.get(), b.data(), bytes, cudaMemcpyHostToDevice), "Copy B to GPU");

    const dim3 threads(kTile, kTile);
    const auto tiles = (n - 1) / kTile + 1;
    BlockGemmKernel<<<dim3(tiles, tiles), threads>>>(device_a.get(), device_b.get(), device_c.get(), n);
    CheckCuda(cudaGetLastError(), "Launch tiled GEMM");

    std::vector<float> result(count);
    CheckCuda(cudaMemcpy(result.data(), device_c.get(), bytes, cudaMemcpyDeviceToHost), "Copy C from GPU");
    return result;
}

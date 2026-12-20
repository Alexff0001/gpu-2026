#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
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

constexpr int tile_size = 16;

__global__ void MultiplyTiles(const float* __restrict__ a,
                              const float* __restrict__ b,
                              float* __restrict__ c, int n) {
    __shared__ float left[tile_size][tile_size];
    __shared__ float right[tile_size][tile_size];
    __shared__ float product[tile_size][tile_size];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int row = blockIdx.y * tile_size + y;
    const int column = blockIdx.x * tile_size + x;
    product[y][x] = 0.0f;

    for (int begin = 0; begin < n; begin += tile_size) {
        // All threads participate, including threads in a partial edge tile.
        left[y][x] = row < n && begin + x < n
            ? a[static_cast<std::size_t>(row) * n + begin + x] : 0.0f;
        right[y][x] = begin + y < n && column < n
            ? b[static_cast<std::size_t>(begin + y) * n + column] : 0.0f;
        __syncthreads();

        float partial = product[y][x];
#pragma unroll
        for (int k = 0; k < tile_size; ++k) {
            partial = fmaf(left[y][k], right[k][x], partial);
        }
        product[y][x] = partial;
        // Prevent the next pair of tiles from overwriting data still in use.
        __syncthreads();
    }

    if (row < n && column < n) {
        c[static_cast<std::size_t>(row) * n + column] = product[y][x];
    }
}

} // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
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
    if (count > std::numeric_limits<std::size_t>::max() / (3 * sizeof(float))) {
        throw std::length_error("Matrix buffers exceed addressable memory");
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

    const unsigned int tiles = (n - 1) / tile_size + 1;
    MultiplyTiles<<<dim3(tiles, tiles), dim3(tile_size, tile_size)>>>(
        device_a, device_b, device_c, n);
    CheckCUDA(cudaGetLastError(), "Block matrix multiplication kernel launch");

    std::vector<float> result(count);
    CheckCUDA(cudaMemcpy(result.data(), device_c, bytes, cudaMemcpyDeviceToHost),
              "Copy result matrix");
    return result;
}

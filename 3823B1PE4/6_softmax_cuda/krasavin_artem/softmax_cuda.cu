#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockSize = 256;
constexpr unsigned kFullWarp = 0xffffffffu;

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCuda(cudaMalloc(&data_, bytes), "cudaMalloc");
    }

    ~DeviceBuffer() {
        cudaFree(data_);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* data() const { return data_; }

private:
    float* data_ = nullptr;
};

struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

struct Sum {
    __device__ float operator()(float a, float b) const { return a + b; }
};

template <typename Operation>
__device__ float WarpReduce(float value, Operation combine) {
    #pragma unroll
    for (int distance = kWarpSize / 2; distance > 0; distance /= 2) {
        value = combine(value, __shfl_down_sync(kFullWarp, value, distance));
    }
    return value;
}

template <int Threads, typename Operation>
__device__ float BlockReduce(float value, float* partials, float identity,
                             Operation combine) {
    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    value = WarpReduce(value, combine);
    if (lane == 0) {
        partials[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = lane < Threads / kWarpSize ? partials[lane] : identity;
        value = WarpReduce(value, combine);
        if (lane == 0) {
            partials[0] = value;
        }
    }
    __syncthreads();
    return partials[0];
}

template <int Items>
__global__ void SoftmaxRowsByWarp(float* data, int rows, int columns) {
    const int row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpSize;
    if (row >= rows) {
        return;
    }

    float* row_data = data + static_cast<std::size_t>(row) * columns;
    const int lane = threadIdx.x % kWarpSize;
    float values[Items];
    float maximum = -CUDART_INF_F;

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int col = lane + i * kWarpSize;
        values[i] = col < columns ? row_data[col] : -CUDART_INF_F;
        maximum = fmaxf(maximum, values[i]);
    }
    maximum = __shfl_sync(kFullWarp, WarpReduce(maximum, Maximum{}), 0);

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int col = lane + i * kWarpSize;
        values[i] = col < columns ? expf(values[i] - maximum) : 0.0f;
        sum += values[i];
    }
    const float scale = 1.0f / __shfl_sync(kFullWarp, WarpReduce(sum, Sum{}), 0);

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int col = lane + i * kWarpSize;
        if (col < columns) {
            row_data[col] = values[i] * scale;
        }
    }
}

template <int Columns, int Threads>
__global__ void SoftmaxVectorizedRows(float* data) {
    constexpr int items = Columns / (Threads * 4);
    __shared__ float maxima[Threads / kWarpSize];
    __shared__ float sums[Threads / kWarpSize];

    auto* row = reinterpret_cast<float4*>(
        data + static_cast<std::size_t>(blockIdx.x) * Columns);
    float4 values[items];
    float maximum = -CUDART_INF_F;

    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const float4 value = row[threadIdx.x + i * Threads];
        values[i] = value;
        maximum = fmaxf(maximum, fmaxf(fmaxf(value.x, value.y), fmaxf(value.z, value.w)));
    }
    maximum = BlockReduce<Threads>(maximum, maxima, -CUDART_INF_F, Maximum{});

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        float4& value = values[i];
        value.x = expf(value.x - maximum);
        value.y = expf(value.y - maximum);
        value.z = expf(value.z - maximum);
        value.w = expf(value.w - maximum);
        sum += (value.x + value.y) + (value.z + value.w);
    }
    const float scale = 1.0f / BlockReduce<Threads>(sum, sums, 0.0f, Sum{});

    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const float4 value = values[i];
        row[threadIdx.x + i * Threads] =
            make_float4(value.x * scale, value.y * scale, value.z * scale, value.w * scale);
    }
}

__global__ void SoftmaxRows(float* data, std::size_t columns) {
    __shared__ float maxima[kBlockSize / kWarpSize];
    __shared__ float sums[kBlockSize / kWarpSize];

    float* row = data + static_cast<std::size_t>(blockIdx.x) * columns;
    float maximum = -CUDART_INF_F;
    for (std::size_t col = threadIdx.x; col < columns; col += kBlockSize) {
        maximum = fmaxf(maximum, row[col]);
    }
    maximum = BlockReduce<kBlockSize>(maximum, maxima, -CUDART_INF_F, Maximum{});

    float sum = 0.0f;
    for (std::size_t col = threadIdx.x; col < columns; col += kBlockSize) {
        const float value = expf(row[col] - maximum);
        row[col] = value;
        sum += value;
    }
    const float scale = 1.0f / BlockReduce<kBlockSize>(sum, sums, 0.0f, Sum{});

    for (std::size_t col = threadIdx.x; col < columns; col += kBlockSize) {
        row[col] *= scale;
    }
}

void LaunchSoftmax(float* data, int rows, std::size_t columns) {
    constexpr int warp_block_size = kWarpSize * kWarpsPerBlock;
    const int warp_blocks = 1 + (rows - 1) / kWarpsPerBlock;

    if (columns <= 32) {
        SoftmaxRowsByWarp<1><<<warp_blocks, warp_block_size>>>(data, rows, columns);
    } else if (columns <= 64) {
        SoftmaxRowsByWarp<2><<<warp_blocks, warp_block_size>>>(data, rows, columns);
    } else if (columns <= 128) {
        SoftmaxRowsByWarp<4><<<warp_blocks, warp_block_size>>>(data, rows, columns);
    } else if (columns <= 256) {
        SoftmaxRowsByWarp<8><<<warp_blocks, warp_block_size>>>(data, rows, columns);
    } else if (columns <= 512) {
        SoftmaxRowsByWarp<16><<<warp_blocks, warp_block_size>>>(data, rows, columns);
    } else if (columns <= 1024) {
        SoftmaxRowsByWarp<32><<<warp_blocks, warp_block_size>>>(data, rows, columns);
    } else if (columns == 2048) {
        SoftmaxVectorizedRows<2048, kBlockSize><<<rows, kBlockSize>>>(data);
    } else if (columns == 4096) {
        SoftmaxVectorizedRows<4096, kBlockSize><<<rows, kBlockSize>>>(data);
    } else if (columns == 8192) {
        SoftmaxVectorizedRows<8192, kBlockSize><<<rows, kBlockSize>>>(data);
    } else if (columns == 16384) {
        SoftmaxVectorizedRows<16384, 512><<<rows, 512>>>(data);
    } else {
        SoftmaxRows<<<rows, kBlockSize>>>(data, columns);
    }
    CheckCuda(cudaGetLastError(), "softmax kernel launch");
}

}

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count < 0 || (row_count == 0 && !input.empty())) {
        throw std::invalid_argument("invalid softmax row count");
    }
    if (input.empty()) {
        return {};
    }

    const auto rows = static_cast<std::size_t>(row_count);
    if (input.size() % rows != 0) {
        throw std::invalid_argument("input size must be divisible by row count");
    }

    std::vector<float> output(input.size());
    const std::size_t bytes = input.size() * sizeof(float);
    DeviceBuffer buffer(bytes);
    CheckCuda(cudaMemcpy(buffer.data(), input.data(), bytes, cudaMemcpyHostToDevice),
              "softmax input transfer");
    LaunchSoftmax(buffer.data(), row_count, input.size() / rows);
    CheckCuda(cudaMemcpy(output.data(), buffer.data(), bytes, cudaMemcpyDeviceToHost),
              "softmax output transfer");
    return output;
}

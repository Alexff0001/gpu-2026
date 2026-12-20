#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>

#include <cstddef>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kBlockSize = 512;
constexpr int kWarpSize = 32;
constexpr int kWarpCount = kBlockSize / kWarpSize;
constexpr std::size_t kLargeMatrixThreshold = 1u << 20;

void CheckCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer() = default;

    void Reserve(std::size_t elementCount) {
        if (elementCount <= capacity_) {
            return;
        }
        float* replacement = nullptr;
        CheckCuda(cudaMalloc(reinterpret_cast<void**>(&replacement),
                             elementCount * sizeof(float)),
                  "cudaMalloc");
        if (data_ != nullptr) {
            CheckCuda(cudaStreamSynchronize(stream()),
                      "cudaStreamSynchronize before realloc");
            cudaFree(data_);
        }
        data_ = replacement;
        capacity_ = elementCount;
    }

    ~DeviceBuffer() {
        if (stream_ != nullptr) {
            cudaStreamSynchronize(stream_);
        }
        if (data_ != nullptr) {
            cudaFree(data_);
        }
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    cudaStream_t stream() {
        if (stream_ == nullptr) {
            CheckCuda(cudaStreamCreateWithFlags(&stream_,
                                                cudaStreamNonBlocking),
                      "cudaStreamCreateWithFlags");
        }
        return stream_;
    }

    float* data() const {
        return data_;
    }

private:
    float* data_ = nullptr;
    std::size_t capacity_ = 0;
    cudaStream_t stream_ = nullptr;
};

DeviceBuffer& GetDeviceBuffer() {
    int device = 0;
    CheckCuda(cudaGetDevice(&device), "cudaGetDevice");
    static thread_local std::map<int, std::unique_ptr<DeviceBuffer>> buffers;
    auto& buffer = buffers[device];
    if (!buffer) {
        buffer = std::make_unique<DeviceBuffer>();
    }
    return *buffer;
}

__device__ __forceinline__ float WarpReduceMax(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ float WarpReduceSum(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ float BlockReduceMax(float value, float* warpValues) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    value = WarpReduceMax(value);
    if (lane == 0) {
        warpValues[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = lane < kWarpCount ? warpValues[lane] : -CUDART_INF_F;
        value = WarpReduceMax(value);
        if (lane == 0) {
            warpValues[0] = value;
        }
    }
    __syncthreads();
    const float result = warpValues[0];
    __syncthreads();
    return result;
}

__device__ float BlockReduceSum(float value, float* warpValues) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    value = WarpReduceSum(value);
    if (lane == 0) {
        warpValues[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = lane < kWarpCount ? warpValues[lane] : 0.0f;
        value = WarpReduceSum(value);
        if (lane == 0) {
            warpValues[0] = value;
        }
    }
    __syncthreads();
    const float result = warpValues[0];
    __syncthreads();
    return result;
}

__global__ void SoftmaxRowsKernel(float* data, std::size_t rowSize) {
    __shared__ float warpValues[kWarpCount];

    const std::size_t rowOffset =
        static_cast<std::size_t>(blockIdx.x) * rowSize;
    const std::size_t thread = threadIdx.x;
    float localMax = -CUDART_INF_F;

    for (std::size_t column = thread; column < rowSize;
         column += blockDim.x) {
        localMax = fmaxf(localMax, data[rowOffset + column]);
    }
    const float rowMax = BlockReduceMax(localMax, warpValues);

    float localSum = 0.0f;
    for (std::size_t column = thread; column < rowSize;
         column += blockDim.x) {
        const float exponent = expf(data[rowOffset + column] - rowMax);
        data[rowOffset + column] = exponent;
        localSum += exponent;
    }
    const float rowSum = BlockReduceSum(localSum, warpValues);
    const float inverseSum = 1.0f / rowSum;

    for (std::size_t column = thread; column < rowSize;
         column += blockDim.x) {
        data[rowOffset + column] *= inverseSum;
    }
}

struct MaximumValue {
    __device__ __forceinline__ float
    operator()(float left, float right) const {
        return fmaxf(left, right);
    }
};

__global__ void __launch_bounds__(512)
Softmax16384Kernel(float* data) {
    constexpr int kValuesPerThread = 8;
    using BlockReduce = cub::BlockReduce<float, kBlockSize>;
    __shared__ typename BlockReduce::TempStorage reduceStorage;
    __shared__ float rowStatistic;

    float4 cached[kValuesPerThread];
    float4* row =
        reinterpret_cast<float4*>(data +
                                  static_cast<std::size_t>(blockIdx.x) *
                                      16384);

    float localMax = -CUDART_INF_F;
    #pragma unroll
    for (int i = 0; i < kValuesPerThread; ++i) {
        cached[i] = row[threadIdx.x + i * kBlockSize];
        localMax = fmaxf(
            localMax,
            fmaxf(fmaxf(cached[i].x, cached[i].y),
                  fmaxf(cached[i].z, cached[i].w)));
    }
    const float rowMax =
        BlockReduce(reduceStorage).Reduce(
        localMax,
        MaximumValue());
    if (threadIdx.x == 0) {
        rowStatistic = rowMax;
    }
    __syncthreads();
    const float stableRowMax = rowStatistic;

    float localSum = 0.0f;
    #pragma unroll
    for (int i = 0; i < kValuesPerThread; ++i) {
        cached[i].x = __expf(cached[i].x - stableRowMax);
        cached[i].y = __expf(cached[i].y - stableRowMax);
        cached[i].z = __expf(cached[i].z - stableRowMax);
        cached[i].w = __expf(cached[i].w - stableRowMax);
        localSum += (cached[i].x + cached[i].y) +
                    (cached[i].z + cached[i].w);
    }
    const float rowSum = BlockReduce(reduceStorage).Sum(localSum);
    if (threadIdx.x == 0) {
        rowStatistic = __fdividef(1.0f, rowSum);
    }
    __syncthreads();
    const float inverseSum = rowStatistic;

    #pragma unroll
    for (int i = 0; i < kValuesPerThread; ++i) {
        cached[i].x *= inverseSum;
        cached[i].y *= inverseSum;
        cached[i].z *= inverseSum;
        cached[i].w *= inverseSum;
        row[threadIdx.x + i * kBlockSize] = cached[i];
    }
}

} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0) {
        throw std::invalid_argument("Row count must be positive");
    }
    if (input.empty()) {
        return {};
    }
    if (input.size() % static_cast<std::size_t>(row_count) != 0) {
        throw std::invalid_argument(
            "Input size must be divisible by the row count");
    }

    const std::size_t rowSize =
        input.size() / static_cast<std::size_t>(row_count);
    const std::size_t bytes = input.size() * sizeof(float);
    DeviceBuffer& deviceData = GetDeviceBuffer();
    deviceData.Reserve(input.size());
    const cudaStream_t stream = deviceData.stream();

    std::vector<float> output;
    if (input.size() >= kLargeMatrixThreshold) {
        std::future<std::vector<float>> outputFuture =
            std::async(std::launch::async,
                       [elementCount = input.size()] {
                           return std::vector<float>(elementCount);
                       });
        output = outputFuture.get();
    } else {
        output.resize(input.size());
    }
    if (rowSize == 16384) {
        CheckCuda(cudaMemcpyAsync(deviceData.data(), input.data(), bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "cudaMemcpyAsync host to device");
        Softmax16384Kernel<<<row_count, kBlockSize, 0, stream>>>(
            deviceData.data());
        CheckCuda(cudaGetLastError(), "Softmax16384Kernel launch");
        CheckCuda(cudaMemcpyAsync(output.data(), deviceData.data(), bytes,
                                  cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync device to host");
        CheckCuda(cudaStreamSynchronize(stream),
                  "cudaStreamSynchronize");
        return output;
    } else {
        CheckCuda(cudaMemcpyAsync(deviceData.data(), input.data(), bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "cudaMemcpyAsync host to device");
        SoftmaxRowsKernel<<<row_count, 256, 0, stream>>>(
            deviceData.data(), rowSize);
    }
    CheckCuda(cudaGetLastError(), "Softmax kernel launch");

    CheckCuda(cudaMemcpyAsync(output.data(), deviceData.data(), bytes,
                              cudaMemcpyDeviceToHost, stream),
              "cudaMemcpyAsync device to host");
    CheckCuda(cudaStreamSynchronize(stream),
              "cudaStreamSynchronize");

    return output;
}

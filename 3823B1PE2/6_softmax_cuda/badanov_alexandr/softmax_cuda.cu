#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cfloat>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWarps = kThreads / kWarpSize;


void CheckCuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(status)
        );
    }
}


__device__ __forceinline__
float WarpReduceMax(float value)
{
    constexpr unsigned int mask = 0xffffffff;

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        value = fmaxf(
            value,
            __shfl_down_sync(mask, value, offset)
        );
    }

    return value;
}


__device__ __forceinline__
float WarpReduceSum(float value)
{
    constexpr unsigned int mask = 0xffffffff;

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        value += __shfl_down_sync(mask, value, offset);
    }

    return value;
}


__device__ __forceinline__
float BlockReduceMax(
    float value,
    float* shared
)
{
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;

    value = WarpReduceMax(value);

    if (lane == 0)
    {
        shared[warp] = value;
    }

    __syncthreads();

    if (warp == 0)
    {
        value = lane < kWarps
            ? shared[lane]
            : -FLT_MAX;

        value = WarpReduceMax(value);

        if (lane == 0)
        {
            shared[0] = value;
        }
    }

    __syncthreads();

    return shared[0];
}


__device__ __forceinline__
float BlockReduceSum(
    float value,
    float* shared
)
{
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;

    value = WarpReduceSum(value);

    if (lane == 0)
    {
        shared[warp] = value;
    }

    __syncthreads();

    if (warp == 0)
    {
        value = lane < kWarps
            ? shared[lane]
            : 0.0f;

        value = WarpReduceSum(value);

        if (lane == 0)
        {
            shared[0] = value;
        }
    }

    __syncthreads();

    return shared[0];
}


__global__
void SoftmaxRowsKernel(
    float* data,
    int cols)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const std::size_t rowOffset =
        static_cast<std::size_t>(row) * cols;

    __shared__ float reduction[kWarps];

    const bool vectorized = (cols % 4 == 0);

    float localMax = -FLT_MAX;

    if (vectorized)
    {
        const int vectorCount = cols / 4;

        const float4* rowData =
            reinterpret_cast<const float4*>(
                data + rowOffset
            );

        for (
            int i = tid;
            i < vectorCount;
            i += blockDim.x
        )
        {
            const float4 value = rowData[i];

            localMax = fmaxf(localMax, value.x);
            localMax = fmaxf(localMax, value.y);
            localMax = fmaxf(localMax, value.z);
            localMax = fmaxf(localMax, value.w);
        }
    }
    else
    {
        for (
            int i = tid;
            i < cols;
            i += blockDim.x
        )
        {
            localMax = fmaxf(
                localMax,
                data[rowOffset + i]
            );
        }
    }

    const float maxValue =
        BlockReduceMax(localMax, reduction);


    float localSum = 0.0f;

    if (vectorized)
    {
        const int vectorCount = cols / 4;

        const float4* rowData =
            reinterpret_cast<const float4*>(
                data + rowOffset
            );

        for (
            int i = tid;
            i < vectorCount;
            i += blockDim.x
        )
        {
            const float4 value = rowData[i];

            localSum += __expf(value.x - maxValue);
            localSum += __expf(value.y - maxValue);
            localSum += __expf(value.z - maxValue);
            localSum += __expf(value.w - maxValue);
        }
    }
    else
    {
        for (
            int i = tid;
            i < cols;
            i += blockDim.x
        )
        {
            localSum += __expf(
                data[rowOffset + i] - maxValue
            );
        }
    }

    const float sum =
        BlockReduceSum(localSum, reduction);

    const float inverseSum = 1.0f / sum;

    if (vectorized)
    {
        const int vectorCount = cols / 4;

        float4* rowData =
            reinterpret_cast<float4*>(
                data + rowOffset
            );

        for (
            int i = tid;
            i < vectorCount;
            i += blockDim.x
        )
        {
            const float4 value = rowData[i];

            float4 result;

            result.x =
                __expf(value.x - maxValue) * inverseSum;

            result.y =
                __expf(value.y - maxValue) * inverseSum;

            result.z =
                __expf(value.z - maxValue) * inverseSum;

            result.w =
                __expf(value.w - maxValue) * inverseSum;

            rowData[i] = result;
        }
    }
    else
    {
        for (
            int i = tid;
            i < cols;
            i += blockDim.x
        )
        {
            data[rowOffset + i] =
                __expf(data[rowOffset + i] - maxValue)
                * inverseSum;
        }
    }
}


class SoftmaxResources
{
public:

    SoftmaxResources() = default;

    SoftmaxResources(const SoftmaxResources&) = delete;
    SoftmaxResources& operator=(const SoftmaxResources&) = delete;

    ~SoftmaxResources()
    {
        Release();
    }


    void Initialize()
    {
        if (initialized_)
        {
            return;
        }

        CheckCuda(
            cudaStreamCreateWithFlags(
                &stream_,
                cudaStreamNonBlocking
            ),
            "cudaStreamCreateWithFlags"
        );

        initialized_ = true;
    }


    void EnsureCapacity(std::size_t requiredBytes)
    {
        if (buffer_ != nullptr &&
            capacityBytes_ >= requiredBytes)
        {
            return;
        }

        float* newBuffer = nullptr;

        CheckCuda(
            cudaMalloc(
                reinterpret_cast<void**>(&newBuffer),
                requiredBytes
            ),
            "cudaMalloc"
        );

        if (buffer_ != nullptr)
        {
            cudaFree(buffer_);
        }

        buffer_ = newBuffer;
        capacityBytes_ = requiredBytes;
    }


    std::vector<float> Execute(
        const std::vector<float>& input,
        int rowCount,
        int cols)
    {
        if (input.empty())
        {
            return {};
        }

        if (
            input.size() >
            std::numeric_limits<std::size_t>::max() / sizeof(float)
        )
        {
            throw std::length_error(
                "Input size overflow"
            );
        }

        const std::size_t bytes =
            input.size() * sizeof(float);

        Initialize();
        EnsureCapacity(bytes);

        std::vector<float> output(input.size());

        CheckCuda(
            cudaMemcpyAsync(
                buffer_,
                input.data(),
                bytes,
                cudaMemcpyHostToDevice,
                stream_
            ),
            "cudaMemcpyAsync(input)"
        );

        SoftmaxRowsKernel<<<
            rowCount,
            kThreads,
            0,
            stream_
        >>>(
            buffer_,
            cols
        );

        CheckCuda(
            cudaGetLastError(),
            "SoftmaxRowsKernel launch"
        );

        CheckCuda(
            cudaMemcpyAsync(
                output.data(),
                buffer_,
                bytes,
                cudaMemcpyDeviceToHost,
                stream_
            ),
            "cudaMemcpyAsync(output)"
        );

        CheckCuda(
            cudaStreamSynchronize(stream_),
            "cudaStreamSynchronize"
        );

        return output;
    }


private:

    cudaStream_t stream_ = nullptr;
    float* buffer_ = nullptr;

    std::size_t capacityBytes_ = 0;
    bool initialized_ = false;


    void Release()
    {
        if (stream_)
        {
            cudaStreamSynchronize(stream_);
        }

        if (buffer_)
        {
            cudaFree(buffer_);
            buffer_ = nullptr;
        }

        if (stream_)
        {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }

        capacityBytes_ = 0;
        initialized_ = false;
    }
};

} // namespace


std::vector<float> SoftmaxCUDA(
    const std::vector<float>& input,
    int row_count)
{
    if (row_count <= 0)
    {
        if (row_count == 0 && input.empty())
        {
            return {};
        }

        throw std::invalid_argument(
            "row_count must be positive"
        );
    }

    if (
        input.size() %
        static_cast<std::size_t>(row_count) != 0
    )
    {
        throw std::invalid_argument(
            "input size must be divisible by row_count"
        );
    }

    if (input.empty())
    {
        return {};
    }

    const std::size_t cols =
        input.size() / static_cast<std::size_t>(row_count);

    if (
        cols == 0 ||
        cols > static_cast<std::size_t>(
            std::numeric_limits<int>::max()
        )
    )
    {
        throw std::invalid_argument(
            "Invalid row size"
        );
    }

    static std::mutex mutex;
    static SoftmaxResources resources;

    std::lock_guard<std::mutex> lock(mutex);

    return resources.Execute(
        input,
        row_count,
        static_cast<int>(cols)
    );
}

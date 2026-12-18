#include "softmax_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
constexpr std::size_t kChunkTargetElements = std::size_t{1} << 23;
constexpr int kNumStreams = 2;

void CheckCudaError(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

__device__ __forceinline__ float FastExp(float exponent) {
    return expf(exponent);
}

struct RunningMaxSum {
    float maximum;
    float sum;
};

__device__ __forceinline__ RunningMaxSum Combine(RunningMaxSum left,
                                                 RunningMaxSum right) {
    if (left.maximum == -INFINITY) return right;
    if (right.maximum == -INFINITY) return left;
    const float combinedMaximum = fmaxf(left.maximum, right.maximum);
    return {combinedMaximum,
            left.sum * FastExp(left.maximum - combinedMaximum) +
                right.sum * FastExp(right.maximum - combinedMaximum)};
}

__device__ __forceinline__ RunningMaxSum WarpReduce(RunningMaxSum value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const RunningMaxSum neighbor{
            __shfl_down_sync(0xffffffffu, value.maximum, offset),
            __shfl_down_sync(0xffffffffu, value.sum, offset)};
        value = Combine(value, neighbor);
    }
    return value;
}

__device__ __forceinline__ void BlockReduce(RunningMaxSum value,
                                            float* sharedMaxima,
                                            float* sharedSums,
                                            int lane, int warp,
                                            float* rowMaximum,
                                            float* inverseSum) {
    if (lane == 0) {
        sharedMaxima[warp] = value.maximum;
        sharedSums[warp] = value.sum;
    }
    __syncthreads();
    if (warp == 0) {
        value = (lane < kWarpsPerBlock)
                    ? RunningMaxSum{sharedMaxima[lane], sharedSums[lane]}
                    : RunningMaxSum{-INFINITY, 0.0f};
        value = WarpReduce(value);
        if (lane == 0) {
            sharedMaxima[0] = value.maximum;
            sharedSums[0] = value.sum;
        }
    }
    __syncthreads();
    *rowMaximum = sharedMaxima[0];
    *inverseSum = 1.0f / sharedSums[0];
}

__global__ void SoftmaxKernelVec4(const float4* __restrict__ input,
                                  float4* __restrict__ output,
                                  int vectorsPerRow) {
    const std::size_t rowOffset =
        static_cast<std::size_t>(blockIdx.x) * vectorsPerRow;
    const float4* row = input + rowOffset;
    float4* outRow = output + rowOffset;
    const int threadId = threadIdx.x;

    float runningMaximum = -INFINITY;
    float runningSum = 0.0f;
    for (int vectorIndex = threadId; vectorIndex < vectorsPerRow;
         vectorIndex += kThreadsPerBlock) {
        const float4 value = row[vectorIndex];
        const float components[4] = {value.x, value.y, value.z, value.w};
        #pragma unroll
        for (int component = 0; component < 4; ++component) {
            const float element = components[component];
            if (element > runningMaximum) {
                runningSum *= FastExp(runningMaximum - element);
                runningMaximum = element;
            }
            runningSum += FastExp(element - runningMaximum);
        }
    }

    __shared__ float sharedMaxima[kWarpsPerBlock];
    __shared__ float sharedSums[kWarpsPerBlock];
    float rowMaximum;
    float inverseSum;
    BlockReduce({runningMaximum, runningSum}, sharedMaxima, sharedSums,
                threadId & 31, threadId >> 5, &rowMaximum, &inverseSum);

    for (int vectorIndex = threadId; vectorIndex < vectorsPerRow;
         vectorIndex += kThreadsPerBlock) {
        const float4 value = row[vectorIndex];
        float4 result;
        result.x = FastExp(value.x - rowMaximum) * inverseSum;
        result.y = FastExp(value.y - rowMaximum) * inverseSum;
        result.z = FastExp(value.z - rowMaximum) * inverseSum;
        result.w = FastExp(value.w - rowMaximum) * inverseSum;
        outRow[vectorIndex] = result;
    }
}

__global__ void SoftmaxKernelScalar(const float* __restrict__ input,
                                    float* __restrict__ output,
                                    int rowSize) {
    const std::size_t rowOffset =
        static_cast<std::size_t>(blockIdx.x) * rowSize;
    const float* row = input + rowOffset;
    float* outRow = output + rowOffset;
    const int threadId = threadIdx.x;

    float runningMaximum = -INFINITY;
    float runningSum = 0.0f;
    for (int columnIndex = threadId; columnIndex < rowSize;
         columnIndex += kThreadsPerBlock) {
        const float element = row[columnIndex];
        if (element > runningMaximum) {
            runningSum *= FastExp(runningMaximum - element);
            runningMaximum = element;
        }
        runningSum += FastExp(element - runningMaximum);
    }

    __shared__ float sharedMaxima[kWarpsPerBlock];
    __shared__ float sharedSums[kWarpsPerBlock];
    float rowMaximum;
    float inverseSum;
    BlockReduce({runningMaximum, runningSum}, sharedMaxima, sharedSums,
                threadId & 31, threadId >> 5, &rowMaximum, &inverseSum);

    for (int columnIndex = threadId; columnIndex < rowSize;
         columnIndex += kThreadsPerBlock) {
        outRow[columnIndex] =
            FastExp(row[columnIndex] - rowMaximum) * inverseSum;
    }
}

struct StreamSlot {
    float* deviceInput = nullptr;
    float* deviceOutput = nullptr;
    float* pinnedInput = nullptr;
    float* pinnedOutput = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t deviceToHostDone = nullptr;
    std::size_t pendingOffset = 0;
    std::size_t pendingSize = 0;
    bool busy = false;

    void ResetPending() {
        busy = false;
        pendingOffset = 0;
        pendingSize = 0;
    }
};

StreamSlot slots[kNumStreams];
std::size_t slotCapacity = 0;
std::mutex slotsMutex;

void EnsureSlots(std::size_t chunkElements) {
    if (slotCapacity >= chunkElements) return;
    if (slotCapacity > 0) {
        CheckCudaError(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        for (StreamSlot& slot : slots) {
            cudaStreamDestroy(slot.stream);
            cudaEventDestroy(slot.deviceToHostDone);
            cudaFree(slot.deviceInput);
            cudaFree(slot.deviceOutput);
            cudaFreeHost(slot.pinnedInput);
            cudaFreeHost(slot.pinnedOutput);
            slot.deviceInput = nullptr;
            slot.deviceOutput = nullptr;
            slot.pinnedInput = nullptr;
            slot.pinnedOutput = nullptr;
            slot.stream = nullptr;
            slot.deviceToHostDone = nullptr;
            slot.ResetPending();
        }
    }
    slotCapacity = chunkElements;
    for (StreamSlot& slot : slots) {
        CheckCudaError(cudaMalloc(&slot.deviceInput,
                                  chunkElements * sizeof(float)),
                       "cudaMalloc(deviceInput)");
        CheckCudaError(cudaMalloc(&slot.deviceOutput,
                                  chunkElements * sizeof(float)),
                       "cudaMalloc(deviceOutput)");
        CheckCudaError(cudaMallocHost(&slot.pinnedInput,
                                      chunkElements * sizeof(float)),
                       "cudaMallocHost(pinnedInput)");
        CheckCudaError(cudaMallocHost(&slot.pinnedOutput,
                                      chunkElements * sizeof(float)),
                       "cudaMallocHost(pinnedOutput)");
        CheckCudaError(cudaStreamCreate(&slot.stream), "cudaStreamCreate");
        CheckCudaError(cudaEventCreateWithFlags(
                           &slot.deviceToHostDone, cudaEventDisableTiming),
                       "cudaEventCreate");
        slot.ResetPending();
    }
}

struct SlotStateGuard {
    ~SlotStateGuard() {
        for (StreamSlot& slot : slots) {
            slot.ResetPending();
        }
        cudaDeviceSynchronize();
    }
};

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input,
                               int row_count) {
    const std::size_t elementCount = input.size();
    if (elementCount == 0 || row_count <= 0) {
        return {};
    }
    const std::size_t rowSize = elementCount / row_count;
    if (rowSize == 0) {
        return {};
    }

    const bool useVectorizedKernel = rowSize % 4 == 0;

    std::lock_guard<std::mutex> lock(slotsMutex);

    std::size_t rowsPerChunk =
        std::max<std::size_t>(1, kChunkTargetElements / rowSize);
    rowsPerChunk = std::min<std::size_t>(
        rowsPerChunk, static_cast<std::size_t>(row_count));
    const std::size_t chunkElements = rowsPerChunk * rowSize;

    EnsureSlots(chunkElements);
    std::vector<float> result(elementCount);

    SlotStateGuard stateGuard;

    const float* source = input.data();
    float* destination = result.data();
    std::size_t processedOffset = 0;
    std::size_t remainingElements = elementCount;
    int slotIndex = 0;

    while (remainingElements > 0) {
        StreamSlot& slot = slots[slotIndex];
        if (slot.busy) {
            CheckCudaError(cudaEventSynchronize(slot.deviceToHostDone),
                           "cudaEventSynchronize");
            std::memcpy(destination + slot.pendingOffset, slot.pinnedOutput,
                        slot.pendingSize * sizeof(float));
            slot.ResetPending();
        }

        const std::size_t chunkElementCount =
            std::min(chunkElements, remainingElements);
        std::memcpy(slot.pinnedInput, source + processedOffset,
                    chunkElementCount * sizeof(float));

        if (useVectorizedKernel) {
            SoftmaxKernelVec4<<<static_cast<unsigned>(chunkElementCount / rowSize),
                                kThreadsPerBlock, 0, slot.stream>>>(
                reinterpret_cast<const float4*>(slot.deviceInput),
                reinterpret_cast<float4*>(slot.deviceOutput),
                static_cast<int>(rowSize / 4));
        } else {
            SoftmaxKernelScalar<<<static_cast<unsigned>(chunkElementCount / rowSize),
                                  kThreadsPerBlock, 0, slot.stream>>>(
                slot.deviceInput, slot.deviceOutput,
                static_cast<int>(rowSize));
        }
        CheckCudaError(cudaGetLastError(), "softmax kernel launch");

        CheckCudaError(cudaMemcpyAsync(slot.pinnedOutput, slot.deviceOutput,
                                       chunkElementCount * sizeof(float),
                                       cudaMemcpyDeviceToHost, slot.stream),
                       "cudaMemcpyAsync D2H");
        CheckCudaError(cudaEventRecord(slot.deviceToHostDone, slot.stream),
                       "cudaEventRecord");

        slot.busy = true;
        slot.pendingOffset = processedOffset;
        slot.pendingSize = chunkElementCount;
        processedOffset += chunkElementCount;
        remainingElements -= chunkElementCount;
        slotIndex = (slotIndex + 1) % kNumStreams;
    }

    for (StreamSlot& slot : slots) {
        if (slot.busy) {
            CheckCudaError(cudaEventSynchronize(slot.deviceToHostDone),
                           "cudaEventSynchronize");
            std::memcpy(destination + slot.pendingOffset, slot.pinnedOutput,
                        slot.pendingSize * sizeof(float));
            slot.ResetPending();
        }
    }
    return result;
}

#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kThreadColumns = 32;
constexpr int kThreadRows = 8;
constexpr int kElementsPerThread = 4;

void CheckCudaError(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

__global__ void NaiveGemmKernel(const float* __restrict__ matrixA,
                                const float* __restrict__ matrixB,
                                float* __restrict__ matrixC,
                                int matrixSize) {
    const int row = blockIdx.y * kThreadRows + threadIdx.y;
    const int firstColumn = (blockIdx.x * kThreadColumns + threadIdx.x) * kElementsPerThread;
    if (row >= matrixSize || firstColumn >= matrixSize) {
        return;
    }

    float sumColumn0 = 0.0f, sumColumn1 = 0.0f, sumColumn2 = 0.0f, sumColumn3 = 0.0f;

    int innerIndex = 0;
    for (; innerIndex + 4 <= matrixSize; innerIndex += 4) {
        const float aFirst  = matrixA[row * matrixSize + innerIndex + 0];
        const float aSecond = matrixA[row * matrixSize + innerIndex + 1];
        const float aThird  = matrixA[row * matrixSize + innerIndex + 2];
        const float aFourth = matrixA[row * matrixSize + innerIndex + 3];

        const float4 bFirstRow  = *reinterpret_cast<const float4*>(
            matrixB + (innerIndex + 0) * matrixSize + firstColumn);
        const float4 bSecondRow = *reinterpret_cast<const float4*>(
            matrixB + (innerIndex + 1) * matrixSize + firstColumn);
        const float4 bThirdRow  = *reinterpret_cast<const float4*>(
            matrixB + (innerIndex + 2) * matrixSize + firstColumn);
        const float4 bFourthRow = *reinterpret_cast<const float4*>(
            matrixB + (innerIndex + 3) * matrixSize + firstColumn);

        sumColumn0 = fmaf(aFirst,  bFirstRow.x,  sumColumn0);
        sumColumn1 = fmaf(aFirst,  bFirstRow.y,  sumColumn1);
        sumColumn2 = fmaf(aFirst,  bFirstRow.z,  sumColumn2);
        sumColumn3 = fmaf(aFirst,  bFirstRow.w,  sumColumn3);

        sumColumn0 = fmaf(aSecond, bSecondRow.x, sumColumn0);
        sumColumn1 = fmaf(aSecond, bSecondRow.y, sumColumn1);
        sumColumn2 = fmaf(aSecond, bSecondRow.z, sumColumn2);
        sumColumn3 = fmaf(aSecond, bSecondRow.w, sumColumn3);

        sumColumn0 = fmaf(aThird,  bThirdRow.x,  sumColumn0);
        sumColumn1 = fmaf(aThird,  bThirdRow.y,  sumColumn1);
        sumColumn2 = fmaf(aThird,  bThirdRow.z,  sumColumn2);
        sumColumn3 = fmaf(aThird,  bThirdRow.w,  sumColumn3);

        sumColumn0 = fmaf(aFourth, bFourthRow.x, sumColumn0);
        sumColumn1 = fmaf(aFourth, bFourthRow.y, sumColumn1);
        sumColumn2 = fmaf(aFourth, bFourthRow.z, sumColumn2);
        sumColumn3 = fmaf(aFourth, bFourthRow.w, sumColumn3);
    }
    for (; innerIndex < matrixSize; ++innerIndex) { 
        const float aValue = matrixA[row * matrixSize + innerIndex];
        const float4 bVector = *reinterpret_cast<const float4*>(
            matrixB + innerIndex * matrixSize + firstColumn);
        sumColumn0 = fmaf(aValue, bVector.x, sumColumn0);
        sumColumn1 = fmaf(aValue, bVector.y, sumColumn1);
        sumColumn2 = fmaf(aValue, bVector.z, sumColumn2);
        sumColumn3 = fmaf(aValue, bVector.w, sumColumn3);
    }

    float4* output = reinterpret_cast<float4*>(matrixC + row * matrixSize + firstColumn);
    output->x = sumColumn0;
    output->y = sumColumn1;
    output->z = sumColumn2;
    output->w = sumColumn3;
}

float* deviceMatrixA = nullptr;
float* deviceMatrixB = nullptr;
float* deviceMatrixC = nullptr;
std::size_t deviceCapacity = 0;

} // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    const std::size_t elementCount = static_cast<std::size_t>(n) * n;
    if (elementCount == 0) {
        return {};
    }

    if (elementCount > deviceCapacity) {
        if (deviceMatrixA) cudaFree(deviceMatrixA);
        if (deviceMatrixB) cudaFree(deviceMatrixB);
        if (deviceMatrixC) cudaFree(deviceMatrixC);
        deviceCapacity = elementCount + elementCount / 4;
        CheckCudaError(cudaMalloc(&deviceMatrixA, deviceCapacity * sizeof(float)),
                       "cudaMalloc(A)");
        CheckCudaError(cudaMalloc(&deviceMatrixB, deviceCapacity * sizeof(float)),
                       "cudaMalloc(B)");
        CheckCudaError(cudaMalloc(&deviceMatrixC, deviceCapacity * sizeof(float)),
                       "cudaMalloc(C)");
    }

    CheckCudaError(
        cudaMemcpy(deviceMatrixA, a.data(), elementCount * sizeof(float),
                   cudaMemcpyHostToDevice),
        "cudaMemcpy H2D (A)");
    CheckCudaError(
        cudaMemcpy(deviceMatrixB, b.data(), elementCount * sizeof(float),
                   cudaMemcpyHostToDevice),
        "cudaMemcpy H2D (B)");

    const dim3 blockSize(kThreadColumns, kThreadRows);
    const dim3 gridSize((n + kThreadColumns * kElementsPerThread - 1) /
                            (kThreadColumns * kElementsPerThread),
                        (n + kThreadRows - 1) / kThreadRows);
    NaiveGemmKernel<<<gridSize, blockSize>>>(deviceMatrixA, deviceMatrixB, deviceMatrixC, n);
    CheckCudaError(cudaGetLastError(), "kernel launch");

    std::vector<float> result(elementCount);

    CheckCudaError(
        cudaMemcpy(result.data(), deviceMatrixC, elementCount * sizeof(float),
                   cudaMemcpyDeviceToHost),
        "cudaMemcpy D2H");

    return result;
}

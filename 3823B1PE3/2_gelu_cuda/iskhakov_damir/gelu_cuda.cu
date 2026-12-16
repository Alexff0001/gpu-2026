#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace {

constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
constexpr float kCubicCoeff    = 0.044715f;

__global__ void GeluKernel(const float* input, float* output, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        const float value = input[index];

        const float tanhArgument = kSqrtTwoOverPi * (value + kCubicCoeff * value * value * value);

        output[index] = value / (1.0f + __expf(-2.0f * tanhArgument));
    }
}

float* deviceInput  = nullptr;
float* deviceOutput = nullptr;
std::size_t deviceCapacity = 0;

void CheckCudaError(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

} // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const std::size_t count = input.size();
    if (count == 0) {
        return {};
    }

    if (count > deviceCapacity) {
        if (deviceInput != nullptr)  cudaFree(deviceInput);
        if (deviceOutput != nullptr) cudaFree(deviceOutput);

        deviceCapacity = count + count / 4; 
        CheckCudaError(cudaMalloc(&deviceInput,  deviceCapacity * sizeof(float)), "cudaMalloc(input)");
        CheckCudaError(cudaMalloc(&deviceOutput, deviceCapacity * sizeof(float)), "cudaMalloc(output)");
    }

    CheckCudaError(
        cudaMemcpy(deviceInput, input.data(), count * sizeof(float), cudaMemcpyHostToDevice),
        "cudaMemcpy H2D");

    const int blockSize = 256;
    const int gridSize = static_cast<int>((count + blockSize - 1) / blockSize);
    GeluKernel<<<gridSize, blockSize>>>(deviceInput, deviceOutput, static_cast<int>(count));
    CheckCudaError(cudaGetLastError(), "kernel launch");

    std::vector<float> result(count);

    CheckCudaError(
        cudaMemcpy(result.data(), deviceOutput, count * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy D2H");

    return result;
}

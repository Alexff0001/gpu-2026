
#include "gelu_cuda.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <stdexcept>

__global__ void GeluKernel(float* data, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        const float x = data[i];
        const float x3 = x * x * x;

        const float p = 0.7978845608f *
                        (x + 0.044715f * x3);

        data[i] = x / (1.0f + __expf(-2.0f * p));
    }
}

static void checkCuda(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const size_t n = input.size();

    if (n == 0) {
        return {};
    }

    const size_t bytes = n * sizeof(float);

    float* buffer_gpu = nullptr;
    std::vector<float> result;

    checkCuda(cudaMalloc(&buffer_gpu, bytes));

    try {
        checkCuda(cudaMemcpy(
            buffer_gpu,
            input.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        const int block_size = 256;
        const int num_blocks =
            (n + block_size - 1) / block_size;

        GeluKernel<<<num_blocks, block_size>>>(
            buffer_gpu, n
        );

        checkCuda(cudaGetLastError());

        // Allocate host memory while GPU is computing
        result.resize(n);

        checkCuda(cudaMemcpy(
            result.data(),
            buffer_gpu,
            bytes,
            cudaMemcpyDeviceToHost
        ));
    }
    catch (...) {
        cudaFree(buffer_gpu);
        throw;
    }

    checkCuda(cudaFree(buffer_gpu));

    return result;
}

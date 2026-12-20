#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>

namespace {

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

__host__ __device__ void multiplyElement(const float* a, const float* b, float* c,
                                         size_t n, size_t row, size_t col) {
    if (row >= n || col >= n) return;

    const size_t offset = row * n;
    float sum = 0.0f;
    #pragma unroll 4
    for (size_t k = 0; k < n; ++k) {
        sum += a[offset + k] * b[k * n + col];
    }
    c[offset + col] = sum;
}

__global__ void naiveGemmKernel(const float* a, const float* b, float* c, int n) {
    const unsigned row = blockIdx.y * blockDim.y + threadIdx.y;
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    multiplyElement(a, b, c, n, row, col);
}

}  // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    const size_t count = static_cast<size_t>(n) * n;
    if (n < 0 || a.size() != count || b.size() != count) {
        throw std::invalid_argument("Expected two n x n matrices");
    }
    if (n == 0) return {};

    const size_t bytes = count * sizeof(float);
    float* buffer = nullptr;
    checkCuda(cudaMalloc(&buffer, 3 * bytes));
    std::unique_ptr<float, decltype(&cudaFree)> storage(buffer, cudaFree);
    float* dA = storage.get();
    float* dB = dA + count;
    float* dC = dB + count;
    checkCuda(cudaMemcpy(dA, a.data(), bytes, cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(dB, b.data(), bytes, cudaMemcpyHostToDevice));

    // Each warp reads consecutive columns of B and writes consecutive elements of C.
    const dim3 block(32, 8);
    const dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);
    naiveGemmKernel<<<grid, block>>>(dA, dB, dC, n);
    checkCuda(cudaGetLastError());

    std::vector<float> result(count);
    checkCuda(cudaMemcpy(result.data(), dC, bytes, cudaMemcpyDeviceToHost));
    return result;
}

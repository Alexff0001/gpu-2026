#include "naive_gemm_cuda.h"
#include <cstddef>
#include <cuda_runtime.h>
#include <stdexcept>

namespace {

void CheckCUDA(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float *data = nullptr;
    std::size_t capacity = 0;

    ~DeviceBuffer() { cudaFree(data); }

    void Reserve(std::size_t count) {
        if (count <= capacity)
            return;
        float *next = nullptr;
        CheckCUDA(cudaMalloc(reinterpret_cast<void **>(&next), count * sizeof(float)));
        cudaFree(data);
        data = next;
        capacity = count;
    }
};

__global__ void NaiveGemmKernel(const float *__restrict__ a, const float *__restrict__ b,
                                float *__restrict__ c, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n)
        return;
    float sum = 0.0f;
    // Adjacent threads read adjacent columns of B and write adjacent elements of C.
    for (int k = 0; k < n; ++k) {
        sum = fmaf(a[static_cast<std::size_t>(row) * n + k],
                   b[static_cast<std::size_t>(k) * n + col], sum);
    }
    c[static_cast<std::size_t>(row) * n + col] = sum;
}

} // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float> &a, const std::vector<float> &b, int n) {

    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("Expected two n*n matrices and n >= 0");
    }
    if (n == 0)
        return {};
    static thread_local DeviceBuffer device_a, device_b, device_c;
    device_a.Reserve(a.size());
    device_b.Reserve(b.size());
    device_c.Reserve(a.size());
    const std::size_t bytes = a.size() * sizeof(float);
    CheckCUDA(cudaMemcpy(device_a.data, a.data(), bytes, cudaMemcpyHostToDevice));
    CheckCUDA(cudaMemcpy(device_b.data, b.data(), bytes, cudaMemcpyHostToDevice));
    const dim3 block(32, 8);
    const dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);
    NaiveGemmKernel<<<grid, block>>>(device_a.data, device_b.data, device_c.data, n);
    CheckCUDA(cudaGetLastError());
    std::vector<float> result(a.size());
    CheckCUDA(cudaMemcpy(result.data(), device_c.data, bytes, cudaMemcpyDeviceToHost));
    return result;
}

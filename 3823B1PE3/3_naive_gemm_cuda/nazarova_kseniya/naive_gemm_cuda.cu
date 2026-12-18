#include "naive_gemm_cuda.h"
#include <cuda_runtime.h>
#include <stdexcept>

namespace {
void require_cuda(cudaError_t error)
{
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

class DeviceArray {
public:
    explicit DeviceArray(size_t length) : bytes(length * sizeof(float))
    {
        require_cuda(cudaMalloc(&ptr, bytes));
    }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(ptr); }

    void upload(const float* src) const
    {
        require_cuda(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice));
    }

    void download(float* dst) const
    {
        require_cuda(cudaMemcpy(dst, ptr, bytes, cudaMemcpyDeviceToHost));
    }

    float* ptr = nullptr;
private:
    size_t bytes;
};

__global__ void multiply(const float* left, const float* right, float* product, size_t n)
{
    const size_t r = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t c = blockIdx.x * (2 * blockDim.x) + threadIdx.x;
    if (r >= n || c >= n) return;

    // Reuse each left operand for two columns without shared memory.
    const size_t next = c + blockDim.x;
    float first = 0.f, second = 0.f;
    for (size_t j = 0; j < n; ++j) {
        const float x = left[r * n + j];
        first = fmaf(x, right[j * n + c], first);
        if (next < n) second = fmaf(x, right[j * n + next], second);
    }
    product[r * n + c] = first;
    if (next < n) product[r * n + next] = second;
}
} // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n)
{
    if (n < 0 || a.size() != size_t(n) * n || b.size() != a.size())
        throw std::invalid_argument("Matrix dimensions do not match");
    if (!n) return {};

    DeviceArray left(a.size()), right(b.size()), product(a.size());
    left.upload(a.data());
    right.upload(b.data());

    const dim3 block(32, 8);
    const dim3 grid((n - 1) / (2 * block.x) + 1, (n - 1) / block.y + 1);
    multiply<<<grid, block>>>(left.ptr, right.ptr, product.ptr, n);
    require_cuda(cudaGetLastError());

    std::vector<float> output(a.size());
    product.download(output.data());
    return output;
}

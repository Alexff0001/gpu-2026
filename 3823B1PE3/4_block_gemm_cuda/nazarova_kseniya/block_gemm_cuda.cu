#include "block_gemm_cuda.h"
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

constexpr int side = 16;

__global__ void tiled_product(const float* left, const float* right, float* product, size_t n)
{
    __shared__ float rows[side][side];
    __shared__ float cols[side][side];
    __shared__ float result[side][side];
    const unsigned u = threadIdx.x, v = threadIdx.y;
    const size_t r = blockIdx.y * side + v;
    const size_t c = blockIdx.x * side + u;
    result[v][u] = 0.f;

    for (size_t p = 0; p < n; p += side) {
        rows[v][u] = (r < n && p + u < n) ? left[r * n + p + u] : 0.f;
        cols[v][u] = (c < n && p + v < n) ? right[(p + v) * n + c] : 0.f;
        __syncthreads();

        float partial = 0.f;
        #pragma unroll
        for (int j = 0; j < side; ++j)
            partial = fmaf(rows[v][j], cols[j][u], partial);
        result[v][u] += partial;
        __syncthreads();
    }
    if (r < n && c < n) product[r * n + c] = result[v][u];
}
} // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n)
{
    if (n < 0 || a.size() != size_t(n) * n || b.size() != a.size())
        throw std::invalid_argument("Matrix dimensions do not match");
    if (!n) return {};

    DeviceArray left(a.size()), right(b.size()), product(a.size());
    left.upload(a.data());
    right.upload(b.data());

    const unsigned count = (n - 1) / side + 1;
    tiled_product<<<dim3(count, count), dim3(side, side)>>>(left.ptr, right.ptr, product.ptr, n);
    require_cuda(cudaGetLastError());

    std::vector<float> output(a.size());
    product.download(output.data());
    return output;
}

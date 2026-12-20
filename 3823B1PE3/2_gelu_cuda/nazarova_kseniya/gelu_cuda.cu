#include "gelu_cuda.h"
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

__global__ void activate(float* values, size_t length)
{
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < length; i += stride) {
        const float x = values[i];
        const float z = 1.5957691216f * x * fmaf(0.044715f, x * x, 1.f);
        values[i] = x / (1.f + expf(-z));
    }
}
} // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input)
{
    if (input.empty()) return {};
    DeviceArray values(input.size());
    values.upload(input.data());

    constexpr int width = 256;
    const size_t blocks = (input.size() + width - 1) / width;
    activate<<<blocks > 4096 ? 4096 : blocks, width>>>(values.ptr, input.size());
    require_cuda(cudaGetLastError());

    std::vector<float> output(input.size());
    values.download(output.data());
    return output;
}

#include "softmax_cuda.h"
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

constexpr int team = 256;

__global__ void normalize(float* data, size_t columns)
{
    const int lane = threadIdx.x;
    float* line = data + blockIdx.x * columns;
    __shared__ float peaks[team], sums[team];

    float peak = line[0];
    for (size_t j = lane; j < columns; j += team)
        peak = fmaxf(peak, line[j]);
    peaks[lane] = peak;
    __syncthreads();
    for (int span = team / 2; span > 0; span /= 2) {
        if (lane < span)
            peaks[lane] = fmaxf(peaks[lane], peaks[lane + span]);
        __syncthreads();
    }

    float total = 0.f;
    for (size_t j = lane; j < columns; j += team) {
        const float weight = expf(line[j] - peaks[0]);
        line[j] = weight;
        total += weight;
    }
    sums[lane] = total;
    __syncthreads();
    for (int span = team / 2; span > 0; span /= 2) {
        if (lane < span) sums[lane] += sums[lane + span];
        __syncthreads();
    }
    const float reciprocal = 1.f / sums[0];
    for (size_t j = lane; j < columns; j += team)
        line[j] *= reciprocal;
}
} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count)
{
    if (input.empty()) return {};
    if (row_count < 1 || input.size() % row_count)
        throw std::invalid_argument("Rows must have equal length");

    DeviceArray matrix(input.size());
    matrix.upload(input.data());
    normalize<<<row_count, team>>>(matrix.ptr, input.size() / row_count);
    require_cuda(cudaGetLastError());

    std::vector<float> output(input.size());
    matrix.download(output.data());
    return output;
}

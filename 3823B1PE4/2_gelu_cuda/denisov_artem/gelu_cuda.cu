#include "gelu_cuda.h"

#include <cuda_runtime.h>

namespace {

__global__ void GeluKernel(const float4* __restrict__ in,
                           float4* __restrict__ out, size_t n4) {
    constexpr float k0 = -2.0f * 0.7978845608028654f;
    constexpr float k1 = -2.0f * 0.7978845608028654f * 0.044715f;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4;
         i += stride) {
        float4 v = in[i];
        float4 r;
        r.x = __fdividef(v.x, 1.0f + __expf(v.x * (k0 + k1 * v.x * v.x)));
        r.y = __fdividef(v.y, 1.0f + __expf(v.y * (k0 + k1 * v.y * v.y)));
        r.z = __fdividef(v.z, 1.0f + __expf(v.z * (k0 + k1 * v.z * v.z)));
        r.w = __fdividef(v.w, 1.0f + __expf(v.w * (k0 + k1 * v.w * v.w)));
        out[i] = r;
    }
}

__global__ void GeluTailKernel(const float* __restrict__ in,
                               float* __restrict__ out, size_t start,
                               size_t n) {
    constexpr float k0 = -2.0f * 0.7978845608028654f;
    constexpr float k1 = -2.0f * 0.7978845608028654f * 0.044715f;
    size_t i = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        out[i] = x / (1.0f + expf(x * (k0 + k1 * x * x)));
    }
}

// Device buffers are allocated once and reused between calls.
struct DeviceBuffers {
    float* in = nullptr;
    float* out = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;

    void Reserve(size_t n) {
        if (!stream) cudaStreamCreate(&stream);
        if (n <= capacity) return;
        if (in) cudaFree(in);
        if (out) cudaFree(out);
        cudaMalloc(&in, n * sizeof(float));
        cudaMalloc(&out, n * sizeof(float));
        capacity = n;
    }
    ~DeviceBuffers() {
        // Intentionally not freed: the CUDA context may already be gone
        // at static destruction time.
    }
};

DeviceBuffers g_buf;

}  // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const size_t n = input.size();
    if (n == 0) return {};
    g_buf.Reserve(n);

    cudaMemcpyAsync(g_buf.in, input.data(), n * sizeof(float),
                    cudaMemcpyHostToDevice, g_buf.stream);

    const size_t n4 = n / 4;
    if (n4 > 0) {
        int device = 0, sms = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        const int threads = 256;
        size_t blocks = (n4 + threads - 1) / threads;
        size_t max_blocks = (size_t)sms * 32;
        if (blocks > max_blocks) blocks = max_blocks;
        GeluKernel<<<(unsigned)blocks, threads, 0, g_buf.stream>>>(
            reinterpret_cast<const float4*>(g_buf.in),
            reinterpret_cast<float4*>(g_buf.out), n4);
    }
    const size_t tail = n - n4 * 4;
    if (tail > 0) {
        GeluTailKernel<<<1, 32, 0, g_buf.stream>>>(g_buf.in, g_buf.out,
                                                     n4 * 4, n);
    }

    // Host allocation overlaps with the GPU work queued above.
    std::vector<float> output(n);

    cudaMemcpyAsync(output.data(), g_buf.out, n * sizeof(float),
                    cudaMemcpyDeviceToHost, g_buf.stream);
    cudaStreamSynchronize(g_buf.stream);
    return output;
}

#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK(call)                                         \
    do {                                                         \
        cudaError_t error = (call);                              \
        if (error != cudaSuccess) {                              \
            throw std::runtime_error(cudaGetErrorString(error)); \
        }                                                        \
    } while (false)

namespace {

constexpr int BLOCK_X = 32;
constexpr int BLOCK_Y = 4;

__global__ void NaiveGemm2x4Kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int n
) {
    const int col = (blockIdx.x * BLOCK_X + threadIdx.x) * 4;
    const int row0 = (blockIdx.y * BLOCK_Y + threadIdx.y) * 2;
    const int row1 = row0 + 1;

    if (col >= n || row0 >= n) {
        return;
    }

    const std::size_t row0Offset = static_cast<std::size_t>(row0) * n;
    const std::size_t row1Offset = static_cast<std::size_t>(row1) * n;

    float4 sum0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 sum1 = make_float4(0.f, 0.f, 0.f, 0.f);

    const int vecIdx = col >> 2;

    #pragma unroll 8
    for (int k = 0; k < n; ++k) {
        const float4 b = reinterpret_cast<const float4*>(
            B + static_cast<std::size_t>(k) * n
        )[vecIdx];

        const float a0 = __ldg(A + row0Offset + k);
        const float a1 = __ldg(A + row1Offset + k);

        sum0.x = fmaf(a0, b.x, sum0.x);
        sum0.y = fmaf(a0, b.y, sum0.y);
        sum0.z = fmaf(a0, b.z, sum0.z);
        sum0.w = fmaf(a0, b.w, sum0.w);

        sum1.x = fmaf(a1, b.x, sum1.x);
        sum1.y = fmaf(a1, b.y, sum1.y);
        sum1.z = fmaf(a1, b.z, sum1.z);
        sum1.w = fmaf(a1, b.w, sum1.w);
    }

    reinterpret_cast<float4*>(C + row0Offset + col)[0] = sum0;
    reinterpret_cast<float4*>(C + row1Offset + col)[0] = sum1;
}

__global__ void NaiveGemmScalarKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int n
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= n || col >= n) {
        return;
    }

    float sum = 0.f;
    const std::size_t rowOffset = static_cast<std::size_t>(row) * n;

    for (int k = 0; k < n; ++k) {
        sum = fmaf(
            A[rowOffset + k],
            B[static_cast<std::size_t>(k) * n + col],
            sum
        );
    }

    C[rowOffset + col] = sum;
}


struct PersistentWorkspace {
    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;
    float* hPinned = nullptr;

    std::size_t capacityBytes = 0;
    cudaStream_t stream = nullptr;

    PersistentWorkspace() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    ~PersistentWorkspace() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
        if (hPinned) cudaFreeHost(hPinned);
    }

    void EnsureCapacity(std::size_t bytes) {
        if (bytes <= capacityBytes) {
            return;
        }

        if (dA) { cudaFree(dA); dA = nullptr; }
        if (dB) { cudaFree(dB); dB = nullptr; }
        if (dC) { cudaFree(dC); dC = nullptr; }
        if (hPinned) { cudaFreeHost(hPinned); hPinned = nullptr; }
        capacityBytes = 0;

        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dA), bytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dB), bytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dC), bytes));
        // Один переиспользуемый pinned-буфер на хосте для D2H без повторного cudaHostRegister.
        CUDA_CHECK(cudaHostAlloc(
            reinterpret_cast<void**>(&hPinned),
            bytes,
            cudaHostAllocDefault
        ));

        capacityBytes = bytes;
    }
};

PersistentWorkspace& GetWorkspace() {
    static PersistentWorkspace ws;
    return ws;
}

} // namespace

std::vector<float> NaiveGemmCUDA(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int n
) {
    if (n <= 0 || (n & (n - 1)) != 0) {
        throw std::invalid_argument(
            "Matrix size must be a positive power of 2"
        );
    }

    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) {
        throw std::invalid_argument(
            "Input matrix sizes do not match n * n"
        );
    }

    const std::size_t bytes = count * sizeof(float);

    PersistentWorkspace& ws = GetWorkspace();
    ws.EnsureCapacity(bytes);

    CUDA_CHECK(cudaMemcpyAsync(
        ws.dA,
        a.data(),
        bytes,
        cudaMemcpyHostToDevice,
        ws.stream
    ));
    CUDA_CHECK(cudaMemcpyAsync(
        ws.dB,
        b.data(),
        bytes,
        cudaMemcpyHostToDevice,
        ws.stream
    ));

    if (n >= 4) {
        dim3 block(BLOCK_X, BLOCK_Y);
        dim3 grid(
            (n + BLOCK_X * 4 - 1) / (BLOCK_X * 4),
            (n + BLOCK_Y * 2 - 1) / (BLOCK_Y * 2)
        );

        NaiveGemm2x4Kernel<<<grid, block, 0, ws.stream>>>(
            ws.dA,
            ws.dB,
            ws.dC,
            n
        );
    } else {
        dim3 block(16, 16);
        dim3 grid((n + 15) / 16, (n + 15) / 16);

        NaiveGemmScalarKernel<<<grid, block, 0, ws.stream>>>(
            ws.dA,
            ws.dB,
            ws.dC,
            n
        );
    }

    CUDA_CHECK(cudaGetLastError());

    std::vector<float> output(count);

    CUDA_CHECK(cudaMemcpyAsync(
        ws.hPinned,
        ws.dC,
        bytes,
        cudaMemcpyDeviceToHost,
        ws.stream
    ));

    CUDA_CHECK(cudaStreamSynchronize(ws.stream));

    std::memcpy(output.data(), ws.hPinned, bytes);

    return output;
}
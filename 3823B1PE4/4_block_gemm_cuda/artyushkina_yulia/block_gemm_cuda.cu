#include "block_gemm_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline void cuda_ok(cudaError_t status, const char* where) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
    }
}

class GemmWorkspace {
public:
    GemmWorkspace() = default;
    ~GemmWorkspace() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }
    GemmWorkspace(const GemmWorkspace&) = delete;
    GemmWorkspace& operator=(const GemmWorkspace&) = delete;

    void ensure(std::size_t elems) {
        if (elems <= elems_) {
            return;
        }
        float* fresh = nullptr;
        cuda_ok(cudaMalloc(reinterpret_cast<void**>(&fresh), 3 * elems * sizeof(float)),
                "cudaMalloc(workspace)");
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
        ptr_ = fresh;
        elems_ = elems;
    }

    float* A() { return ptr_; }
    float* B() { return ptr_ + elems_; }
    float* C() { return ptr_ + 2 * elems_; }

private:
    float* ptr_ = nullptr;
    std::size_t elems_ = 0;
};

constexpr int kFastTileK = 32;
constexpr int kFastTileM = 64;
constexpr int kFastTileN = 128;

__global__ __launch_bounds__(256, 2)
void gemm_fast_kernel(const float* __restrict__ A,
                      const float* __restrict__ B,
                      float* __restrict__ C,
                      int n) {
    __shared__ __align__(16) float tileA[kFastTileK][kFastTileM + 4];
    __shared__ __align__(16) float tileB[kFastTileK][kFastTileN];

    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int baseRow = blockIdx.y * kFastTileM;
    const int baseCol = blockIdx.x * kFastTileN;

    float4 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    for (int k0 = 0; k0 < n; k0 += kFastTileK) {
#pragma unroll
        for (int idx = tid; idx < kFastTileM * kFastTileK / 4; idx += 256) {
            const int r = idx / (kFastTileK / 4);
            const int kk = (idx % (kFastTileK / 4)) * 4;
            const float4 v = *reinterpret_cast<const float4*>(
                A + (baseRow + r) * n + k0 + kk);
            tileA[kk + 0][r] = v.x;
            tileA[kk + 1][r] = v.y;
            tileA[kk + 2][r] = v.z;
            tileA[kk + 3][r] = v.w;
        }

#pragma unroll
        for (int idx = tid; idx < kFastTileK * kFastTileN / 4; idx += 256) {
            const int kk = idx / (kFastTileN / 4);
            const int jj = (idx % (kFastTileN / 4)) * 4;
            *reinterpret_cast<float4*>(&tileB[kk][jj]) =
                *reinterpret_cast<const float4*>(
                    B + (k0 + kk) * n + baseCol + jj);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kFastTileK; ++kk) {
            const float4 aLo = *reinterpret_cast<const float4*>(
                &tileA[kk][threadIdx.y * 8]);
            const float4 aHi = *reinterpret_cast<const float4*>(
                &tileA[kk][threadIdx.y * 8 + 4]);
            const float av[8] = {aLo.x, aLo.y, aLo.z, aLo.w,
                                 aHi.x, aHi.y, aHi.z, aHi.w};
            const float4 bv = *reinterpret_cast<const float4*>(
                &tileB[kk][threadIdx.x * 4]);

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r].x = fmaf(av[r], bv.x, acc[r].x);
                acc[r].y = fmaf(av[r], bv.y, acc[r].y);
                acc[r].z = fmaf(av[r], bv.z, acc[r].z);
                acc[r].w = fmaf(av[r], bv.w, acc[r].w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int outRow = baseRow + threadIdx.y * 8 + r;
        const int outCol = baseCol + threadIdx.x * 4;
        *reinterpret_cast<float4*>(C + outRow * n + outCol) = acc[r];
    }
}

__global__ void gemm_small_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int n) {
    __shared__ float sA[16][16];
    __shared__ float sB[16][16];

    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int row = blockIdx.y * 16 + ly;
    const int col = blockIdx.x * 16 + lx;

    float acc = 0.f;
    for (int k0 = 0; k0 < n; k0 += 16) {
        sA[ly][lx] = (row < n && k0 + lx < n) ? A[row * n + k0 + lx] : 0.f;
        sB[ly][lx] = (k0 + ly < n && col < n) ? B[(k0 + ly) * n + col] : 0.f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            acc = fmaf(sA[ly][kk], sB[kk][lx], acc);
        }
        __syncthreads();
    }
    if (row < n && col < n) {
        C[row * n + col] = acc;
    }
}

}  // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n <= 0) {
        return {};
    }
    const std::size_t total = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    if (a.size() != total || b.size() != total) {
        throw std::invalid_argument("BlockGemmCUDA: matrix size mismatch");
    }

    const std::size_t bytes = total * sizeof(float);

    static thread_local GemmWorkspace ws;
    ws.ensure(total);
    float* dA = ws.A();
    float* dB = ws.B();
    float* dC = ws.C();

    cuda_ok(cudaMemcpyAsync(dA, a.data(), bytes, cudaMemcpyHostToDevice, 0),
            "cudaMemcpyAsync(A)");
    cuda_ok(cudaMemcpyAsync(dB, b.data(), bytes, cudaMemcpyHostToDevice, 0),
            "cudaMemcpyAsync(B)");

    if ((n & 127) == 0) {
        const dim3 grid(n / kFastTileN, n / kFastTileM);
        const dim3 block(32, 8);
        gemm_fast_kernel<<<grid, block, 0, 0>>>(dA, dB, dC, n);
    } else {
        const unsigned g = static_cast<unsigned>((n + 15) / 16);
        gemm_small_kernel<<<dim3(g, g), dim3(16, 16), 0, 0>>>(dA, dB, dC, n);
    }
    cuda_ok(cudaGetLastError(), "kernel launch");

    std::vector<float> out(total);
    cuda_ok(cudaMemcpyAsync(out.data(), dC, bytes, cudaMemcpyDeviceToHost, 0),
            "cudaMemcpyAsync(C)");
    cuda_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    return out;
}
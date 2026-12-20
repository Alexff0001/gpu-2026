#include "block_gemm_cuda.h"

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

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;

constexpr int THREADS_X = BN / TN; // 16
constexpr int THREADS_Y = BM / TM; // 16

__global__ void BlockGemmTiledKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int n
) {
    // +1 по ведущей размерности устраняет bank conflicts в shared memory.
    __shared__ float sA[BK][BM + 1];
    __shared__ float sB[BK][BN + 1];

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * THREADS_X + tx; // 0..255

    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    float regC[TM][TN] = {
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}
    };

    float regA[TM];
    float regB[TN];


    const int loadARow = tid >> 2;        
    const int loadACol = (tid & 3) << 2;  

    const int loadBRow = tid >> 4;        
    const int loadBCol = (tid & 15) << 2; 

    const std::size_t globalARow = static_cast<std::size_t>(blockRow + loadARow) * n;

    for (int kBase = 0; kBase < n; kBase += BK) {
        const float4 aVec = reinterpret_cast<const float4*>(
            A + globalARow + kBase + loadACol
        )[0];

        sA[loadACol + 0][loadARow] = aVec.x;
        sA[loadACol + 1][loadARow] = aVec.y;
        sA[loadACol + 2][loadARow] = aVec.z;
        sA[loadACol + 3][loadARow] = aVec.w;

        const float4 bVec = reinterpret_cast<const float4*>(
            B + static_cast<std::size_t>(kBase + loadBRow) * n + blockCol + loadBCol
        )[0];

        sB[loadBRow][loadBCol + 0] = bVec.x;
        sB[loadBRow][loadBCol + 1] = bVec.y;
        sB[loadBRow][loadBCol + 2] = bVec.z;
        sB[loadBRow][loadBCol + 3] = bVec.w;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                regA[i] = sA[k][ty * TM + i];
            }

            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                regB[j] = sB[k][tx * TN + j];
            }

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    regC[i][j] = fmaf(regA[i], regB[j], regC[i][j]);
                }
            }
        }

        __syncthreads();
    }

    const int outRowBase = blockRow + ty * TM;
    const int outCol = blockCol + tx * TN;

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const std::size_t rowOffset = static_cast<std::size_t>(outRowBase + i) * n + outCol;
        reinterpret_cast<float4*>(C + rowOffset)[0] = make_float4(
            regC[i][0],
            regC[i][1],
            regC[i][2],
            regC[i][3]
        );
    }
}

template <int TILE>
__global__ void BlockGemmSmallKernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int n
) {
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int col = blockIdx.x * TILE + tx;
    const int row = blockIdx.y * TILE + ty;

    float sum = 0.f;

    for (int kBase = 0; kBase < n; kBase += TILE) {
        sA[ty][tx] = (row < n && (kBase + tx) < n)
            ? A[static_cast<std::size_t>(row) * n + kBase + tx]
            : 0.f;
        sB[ty][tx] = ((kBase + ty) < n && col < n)
            ? B[static_cast<std::size_t>(kBase + ty) * n + col]
            : 0.f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum = fmaf(sA[ty][k], sB[k][tx], sum);
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        C[static_cast<std::size_t>(row) * n + col] = sum;
    }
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

std::vector<float> BlockGemmCUDA(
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

    if (n >= 64) {
        dim3 block(THREADS_X, THREADS_Y);
        dim3 grid(n / BN, n / BM);

        BlockGemmTiledKernel<<<grid, block, 0, ws.stream>>>(
            ws.dA,
            ws.dB,
            ws.dC,
            n
        );
    } else {
        constexpr int SMALL_TILE = 16;
        dim3 block(SMALL_TILE, SMALL_TILE);
        dim3 grid((n + SMALL_TILE - 1) / SMALL_TILE, (n + SMALL_TILE - 1) / SMALL_TILE);

        BlockGemmSmallKernel<SMALL_TILE><<<grid, block, 0, ws.stream>>>(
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
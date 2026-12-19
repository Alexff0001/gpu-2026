#include "naive_gemm_cuda.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <limits>

namespace {
inline void CheckCuda(cudaError_t s, const char* op) { if (s != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(s)); }
__global__ void NaiveGemmKernel(const float* a, const float* b, float* c, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) sum = fmaf(a[row * n + k], b[k * n + col], sum);
        c[row * n + col] = sum;
    }
}
}
std::vector<float> NaiveGemmCUDA(const std::vector<float>& a, const std::vector<float>& b, int n) {
    if (n <= 0) { if (n == 0 && a.empty() && b.empty()) return {}; throw std::invalid_argument("n must be positive"); }
    const std::size_t count = static_cast<std::size_t>(n) * n;
    if (a.size() != count || b.size() != count) throw std::invalid_argument("Matrix sizes must equal n*n");
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) throw std::overflow_error("Matrix is too large");
    std::vector<float> c(count);
    const std::size_t bytes = count * sizeof(float);
    float *da=nullptr, *db=nullptr, *dc=nullptr;
    try {
        CheckCuda(cudaMalloc(&da, bytes), "cudaMalloc(A)"); CheckCuda(cudaMalloc(&db, bytes), "cudaMalloc(B)"); CheckCuda(cudaMalloc(&dc, bytes), "cudaMalloc(C)");
        CheckCuda(cudaMemcpy(da,a.data(),bytes,cudaMemcpyHostToDevice),"copy A"); CheckCuda(cudaMemcpy(db,b.data(),bytes,cudaMemcpyHostToDevice),"copy B");
        dim3 threads(16,16); dim3 blocks((n+15)/16,(n+15)/16);
        NaiveGemmKernel<<<blocks,threads>>>(da,db,dc,n); CheckCuda(cudaGetLastError(),"kernel launch"); CheckCuda(cudaDeviceSynchronize(),"kernel execution");
        CheckCuda(cudaMemcpy(c.data(),dc,bytes,cudaMemcpyDeviceToHost),"copy C");
    } catch (...) { if(da)cudaFree(da); if(db)cudaFree(db); if(dc)cudaFree(dc); throw; }
    CheckCuda(cudaFree(da),"free A"); CheckCuda(cudaFree(db),"free B"); CheckCuda(cudaFree(dc),"free C"); return c;
}

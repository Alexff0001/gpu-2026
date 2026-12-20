#include "block_gemm_cuda.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {
inline void CheckCuda(cudaError_t s, const char* op) { if(s!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(s)); }
constexpr int TILE = 16;
__global__ void BlockGemmKernel(const float* a,const float* b,float* c,int n) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];
    const int row=blockIdx.y*TILE+threadIdx.y;
    const int col=blockIdx.x*TILE+threadIdx.x;
    float sum=0.0f;
    for(int base=0;base<n;base+=TILE) {
        const int aCol=base+threadIdx.x;
        const int bRow=base+threadIdx.y;
        tileA[threadIdx.y][threadIdx.x]=(row<n && aCol<n)?a[row*n+aCol]:0.0f;
        tileB[threadIdx.y][threadIdx.x]=(bRow<n && col<n)?b[bRow*n+col]:0.0f;
        __syncthreads();
        #pragma unroll
        for(int k=0;k<TILE;++k) sum=fmaf(tileA[threadIdx.y][k],tileB[k][threadIdx.x],sum);
        __syncthreads();
    }
    if(row<n && col<n) c[row*n+col]=sum;
}
}
std::vector<float> BlockGemmCUDA(const std::vector<float>& a,const std::vector<float>& b,int n) {
    if(n<=0){if(n==0&&a.empty()&&b.empty())return {};throw std::invalid_argument("n must be positive");}
    const std::size_t count=static_cast<std::size_t>(n)*n;
    if(a.size()!=count||b.size()!=count)throw std::invalid_argument("Matrix sizes must equal n*n");
    std::vector<float> c(count); const std::size_t bytes=count*sizeof(float);
    float *da=nullptr,*db=nullptr,*dc=nullptr;
    try {
        CheckCuda(cudaMalloc(&da,bytes),"cudaMalloc(A)"); CheckCuda(cudaMalloc(&db,bytes),"cudaMalloc(B)"); CheckCuda(cudaMalloc(&dc,bytes),"cudaMalloc(C)");
        CheckCuda(cudaMemcpy(da,a.data(),bytes,cudaMemcpyHostToDevice),"copy A"); CheckCuda(cudaMemcpy(db,b.data(),bytes,cudaMemcpyHostToDevice),"copy B");
        dim3 threads(TILE,TILE),blocks((n+TILE-1)/TILE,(n+TILE-1)/TILE);
        BlockGemmKernel<<<blocks,threads>>>(da,db,dc,n); CheckCuda(cudaGetLastError(),"kernel launch"); CheckCuda(cudaDeviceSynchronize(),"kernel execution");
        CheckCuda(cudaMemcpy(c.data(),dc,bytes,cudaMemcpyDeviceToHost),"copy C");
    } catch(...) {if(da)cudaFree(da);if(db)cudaFree(db);if(dc)cudaFree(dc);throw;}
    CheckCuda(cudaFree(da),"free A");CheckCuda(cudaFree(db),"free B");CheckCuda(cudaFree(dc),"free C");return c;
}

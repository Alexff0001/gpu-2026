#include <cfloat>
#include "softmax_cuda.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <limits>

namespace {
inline void CheckCuda(cudaError_t s,const char* op){if(s!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(s));}
__global__ void SoftmaxRowsKernel(const float* x,float* y,int cols) {
    const int row=blockIdx.x; const int tid=threadIdx.x;
    __shared__ float reduction[256];
    float localMax=-FLT_MAX;
    for(int j=tid;j<cols;j+=blockDim.x) localMax=fmaxf(localMax,x[static_cast<std::size_t>(row)*cols+j]);
    reduction[tid]=localMax; __syncthreads();
    for(int stride=blockDim.x/2;stride>0;stride>>=1){if(tid<stride)reduction[tid]=fmaxf(reduction[tid],reduction[tid+stride]);__syncthreads();}
    const float maxValue=reduction[0];
    float localSum=0.0f;
    for(int j=tid;j<cols;j+=blockDim.x)localSum+=expf(x[static_cast<std::size_t>(row)*cols+j]-maxValue);
    reduction[tid]=localSum;__syncthreads();
    for(int stride=blockDim.x/2;stride>0;stride>>=1){if(tid<stride)reduction[tid]+=reduction[tid+stride];__syncthreads();}
    const float denom=reduction[0];
    for(int j=tid;j<cols;j+=blockDim.x)y[static_cast<std::size_t>(row)*cols+j]=expf(x[static_cast<std::size_t>(row)*cols+j]-maxValue)/denom;
}
}
std::vector<float> SoftmaxCUDA(const std::vector<float>& input,int row_count) {
    if(row_count<=0){if(input.empty()&&row_count==0)return {};throw std::invalid_argument("row_count must be positive");}
    if(input.size()%static_cast<std::size_t>(row_count)!=0)throw std::invalid_argument("input size must be divisible by row_count");
    const std::size_t count=input.size(); if(count==0)return {};
    const std::size_t cols=count/static_cast<std::size_t>(row_count);
    if(cols==0||cols>static_cast<std::size_t>(std::numeric_limits<int>::max()))throw std::invalid_argument("Invalid row size");
    std::vector<float> output(count);const std::size_t bytes=count*sizeof(float);float *dx=nullptr,*dy=nullptr;
    try{CheckCuda(cudaMalloc(&dx,bytes),"cudaMalloc(input)");CheckCuda(cudaMalloc(&dy,bytes),"cudaMalloc(output)");CheckCuda(cudaMemcpy(dx,input.data(),bytes,cudaMemcpyHostToDevice),"copy input");SoftmaxRowsKernel<<<row_count,256>>>(dx,dy,static_cast<int>(cols));CheckCuda(cudaGetLastError(),"kernel launch");CheckCuda(cudaDeviceSynchronize(),"kernel execution");CheckCuda(cudaMemcpy(output.data(),dy,bytes,cudaMemcpyDeviceToHost),"copy output");}
    catch(...){if(dx)cudaFree(dx);if(dy)cudaFree(dy);throw;}CheckCuda(cudaFree(dx),"free input");CheckCuda(cudaFree(dy),"free output");return output;
}

#include "gemm_cublas.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdexcept>
#include <string>

namespace {
inline void CheckCuda(cudaError_t s,const char* op){if(s!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(s));}
inline void CheckBlas(cublasStatus_t s,const char* op){if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(op)+": cuBLAS status "+std::to_string(static_cast<int>(s)));}
}
std::vector<float> GemmCUBLAS(const std::vector<float>& a,const std::vector<float>& b,int n) {
    if(n<=0){if(n==0&&a.empty()&&b.empty())return {};throw std::invalid_argument("n must be positive");}
    const std::size_t count=static_cast<std::size_t>(n)*n;
    if(a.size()!=count||b.size()!=count)throw std::invalid_argument("Matrix sizes must equal n*n");
    std::vector<float> c(count); const std::size_t bytes=count*sizeof(float);
    float *da=nullptr,*db=nullptr,*dc=nullptr; cublasHandle_t handle=nullptr;
    try {
        CheckCuda(cudaMalloc(&da,bytes),"cudaMalloc(A)");CheckCuda(cudaMalloc(&db,bytes),"cudaMalloc(B)");CheckCuda(cudaMalloc(&dc,bytes),"cudaMalloc(C)");
        CheckCuda(cudaMemcpy(da,a.data(),bytes,cudaMemcpyHostToDevice),"copy A");CheckCuda(cudaMemcpy(db,b.data(),bytes,cudaMemcpyHostToDevice),"copy B");
        CheckBlas(cublasCreate(&handle),"cublasCreate");
        const float alpha=1.0f,beta=0.0f;
        // Row-major C=A*B is column-major C^T=B^T*A^T.
        CheckBlas(cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,n,n,&alpha,db,n,da,n,&beta,dc,n),"cublasSgemm");
        CheckCuda(cudaDeviceSynchronize(),"cuBLAS execution");CheckCuda(cudaMemcpy(c.data(),dc,bytes,cudaMemcpyDeviceToHost),"copy C");
    } catch(...) {if(handle)cublasDestroy(handle);if(da)cudaFree(da);if(db)cudaFree(db);if(dc)cudaFree(dc);throw;}
    CheckBlas(cublasDestroy(handle),"cublasDestroy");CheckCuda(cudaFree(da),"free A");CheckCuda(cudaFree(db),"free B");CheckCuda(cudaFree(dc),"free C");return c;
}

#include "gemm_cublas.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstddef>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckCuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(status)
        );
    }
}

void CheckBlas(cublasStatus_t status, const char* operation)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error(
            std::string(operation) +
            ": cuBLAS status " +
            std::to_string(static_cast<int>(status))
        );
    }
}


class GemmResources
{
public:

    GemmResources() = default;

    GemmResources(const GemmResources&) = delete;
    GemmResources& operator=(const GemmResources&) = delete;

    ~GemmResources()
    {
        Release();
    }


    void Initialize()
    {
        if (initialized_)
        {
            return;
        }

        try
        {
            CheckCuda(
                cudaStreamCreateWithFlags(
                    &stream_,
                    cudaStreamNonBlocking
                ),
                "cudaStreamCreateWithFlags"
            );

            CheckBlas(
                cublasCreate(&handle_),
                "cublasCreate"
            );

            CheckBlas(
                cublasSetStream(handle_, stream_),
                "cublasSetStream"
            );

            initialized_ = true;
        }
        catch (...)
        {
            Release();
            throw;
        }
    }


    void EnsureCapacity(std::size_t requiredBytes)
    {
        if (capacityBytes_ >= requiredBytes)
        {
            return;
        }

        float* newA = nullptr;
        float* newB = nullptr;
        float* newC = nullptr;

        try
        {
            CheckCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&newA),
                    requiredBytes
                ),
                "cudaMalloc(A)"
            );

            CheckCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&newB),
                    requiredBytes
                ),
                "cudaMalloc(B)"
            );

            CheckCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&newC),
                    requiredBytes
                ),
                "cudaMalloc(C)"
            );
        }
        catch (...)
        {
            if (newA) cudaFree(newA);
            if (newB) cudaFree(newB);
            if (newC) cudaFree(newC);

            throw;
        }

        if (deviceA_) cudaFree(deviceA_);
        if (deviceB_) cudaFree(deviceB_);
        if (deviceC_) cudaFree(deviceC_);

        deviceA_ = newA;
        deviceB_ = newB;
        deviceC_ = newC;

        capacityBytes_ = requiredBytes;
    }


    std::vector<float> Execute(
        const std::vector<float>& a,
        const std::vector<float>& b,
        int n)
    {
        const std::size_t dimension =
            static_cast<std::size_t>(n);

        if (dimension >
            std::numeric_limits<std::size_t>::max() / dimension)
        {
            throw std::length_error("Matrix size overflow");
        }

        const std::size_t count = dimension * dimension;

        if (count >
            std::numeric_limits<std::size_t>::max() / sizeof(float))
        {
            throw std::length_error("Matrix byte size overflow");
        }

        if (a.size() != count || b.size() != count)
        {
            throw std::invalid_argument(
                "Matrix sizes must equal n*n"
            );
        }

        if (count == 0)
        {
            return {};
        }

        const std::size_t bytes = count * sizeof(float);

        Initialize();
        EnsureCapacity(bytes);

        std::vector<float> result(count);

        CheckCuda(
            cudaMemcpyAsync(
                deviceA_,
                a.data(),
                bytes,
                cudaMemcpyHostToDevice,
                stream_
            ),
            "cudaMemcpyAsync(A)"
        );

        CheckCuda(
            cudaMemcpyAsync(
                deviceB_,
                b.data(),
                bytes,
                cudaMemcpyHostToDevice,
                stream_
            ),
            "cudaMemcpyAsync(B)"
        );

        const float alpha = 1.0f;
        const float beta = 0.0f;

        /*
         * Входные матрицы хранятся в row-major.
         *
         * cuBLAS использует column-major.
         *
         * Поэтому:
         *
         * C^T = B^T * A^T
         *
         * Передаем B первым операндом, A вторым.
         */

        CheckBlas(
            cublasSgemm(
                handle_,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n,
                n,
                n,
                &alpha,
                deviceB_,
                n,
                deviceA_,
                n,
                &beta,
                deviceC_,
                n
            ),
            "cublasSgemm"
        );

        CheckCuda(
            cudaMemcpyAsync(
                result.data(),
                deviceC_,
                bytes,
                cudaMemcpyDeviceToHost,
                stream_
            ),
            "cudaMemcpyAsync(C)"
        );

        CheckCuda(
            cudaStreamSynchronize(stream_),
            "cudaStreamSynchronize"
        );

        return result;
    }


private:

    cublasHandle_t handle_ = nullptr;
    cudaStream_t stream_ = nullptr;

    float* deviceA_ = nullptr;
    float* deviceB_ = nullptr;
    float* deviceC_ = nullptr;

    std::size_t capacityBytes_ = 0;

    bool initialized_ = false;


    void Release()
    {
        if (stream_)
        {
            cudaStreamSynchronize(stream_);
        }

        if (deviceA_)
        {
            cudaFree(deviceA_);
            deviceA_ = nullptr;
        }

        if (deviceB_)
        {
            cudaFree(deviceB_);
            deviceB_ = nullptr;
        }

        if (deviceC_)
        {
            cudaFree(deviceC_);
            deviceC_ = nullptr;
        }

        if (handle_)
        {
            cublasDestroy(handle_);
            handle_ = nullptr;
        }

        if (stream_)
        {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }

        capacityBytes_ = 0;
        initialized_ = false;
    }
};

} // namespace


std::vector<float> GemmCUBLAS(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int n)
{
    if (n <= 0)
    {
        if (n == 0 && a.empty() && b.empty())
        {
            return {};
        }

        throw std::invalid_argument(
            "n must be positive"
        );
    }

    static std::mutex mutex;
    static GemmResources resources;

    std::lock_guard<std::mutex> lock(mutex);

    return resources.Execute(a, b, n);
}
#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

void CheckCublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) +
                                 " failed with cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

constexpr int kComputeLaneCount = 8;
constexpr int kStripThreshold = 1024;

struct ComputeLane {
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;

    void Init() {
        CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
        try {
            CheckCublas(cublasCreate(&handle), "cublasCreate");
            CheckCublas(cublasSetStream(handle, stream), "cublasSetStream");
            CheckCublas(cublasSetPointerMode(handle,
                                             CUBLAS_POINTER_MODE_HOST),
                        "cublasSetPointerMode");
            CheckCublas(cublasSetMathMode(handle,
                                          CUBLAS_TF32_TENSOR_OP_MATH),
                        "cublasSetMathMode");
        } catch (...) {
            Release();
            throw;
        }
    }

    void Release() noexcept {
        if (handle != nullptr) {
            cublasDestroy(handle);
        }
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
        handle = nullptr;
        stream = nullptr;
    }

    ~ComputeLane() {
        Release();
    }
};

class CublasWorkspace {
public:
    CublasWorkspace() {
        CheckCuda(cudaStreamCreateWithFlags(&uploadStream_,
                                            cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags upload");
        try {
            CheckCuda(cudaEventCreateWithFlags(&uploadReady_,
                                               cudaEventDisableTiming),
                      "cudaEventCreateWithFlags");
            for (ComputeLane& lane : lanes_) {
                lane.Init();
            }
        } catch (...) {
            for (ComputeLane& lane : lanes_) {
                lane.Release();
            }
            if (uploadReady_ != nullptr) {
                cudaEventDestroy(uploadReady_);
            }
            cudaStreamDestroy(uploadStream_);
            throw;
        }
    }

    ~CublasWorkspace() {
        if (uploadStream_ != nullptr) {
            cudaStreamSynchronize(uploadStream_);
        }
        for (ComputeLane& lane : lanes_) {
            if (lane.stream != nullptr) {
                cudaStreamSynchronize(lane.stream);
            }
            lane.Release();
        }
        if (uploadReady_ != nullptr) {
            cudaEventDestroy(uploadReady_);
        }
        if (uploadStream_ != nullptr) {
            cudaStreamDestroy(uploadStream_);
        }
        if (deviceMemory_ != nullptr) {
            cudaFree(deviceMemory_);
        }
    }

    CublasWorkspace(const CublasWorkspace&) = delete;
    CublasWorkspace& operator=(const CublasWorkspace&) = delete;

    void EnsureCapacity(std::size_t elementCount) {
        if (elementCount <= capacity_) {
            return;
        }

        const std::size_t bytes = elementCount * sizeof(float);
        float* newMemory = nullptr;
        try {
            CheckCuda(cudaMalloc(reinterpret_cast<void**>(&newMemory),
                                 3 * bytes),
                      "cudaMalloc combined workspace");
            CheckCuda(cudaStreamSynchronize(uploadStream_),
                      "cudaStreamSynchronize");
        } catch (...) {
            if (newMemory != nullptr) cudaFree(newMemory);
            throw;
        }

        if (deviceMemory_ != nullptr) cudaFree(deviceMemory_);
        deviceMemory_ = newMemory;
        capacity_ = elementCount;
    }

    cudaStream_t UploadStream() const {
        return uploadStream_;
    }

    cudaEvent_t UploadReady() const {
        return uploadReady_;
    }

    ComputeLane& Lane(int index) {
        return lanes_[index];
    }

    std::mutex& Mutex() {
        return mutex_;
    }

    float* A() const {
        return deviceMemory_;
    }

    float* B() const {
        return deviceMemory_ + capacity_;
    }

    float* C() const {
        return deviceMemory_ + 2 * capacity_;
    }

private:
    cudaStream_t uploadStream_ = nullptr;
    cudaEvent_t uploadReady_ = nullptr;
    ComputeLane lanes_[kComputeLaneCount];
    float* deviceMemory_ = nullptr;
    std::size_t capacity_ = 0;
    std::mutex mutex_;
};

CublasWorkspace& GetWorkspace() {
    static CublasWorkspace workspace;
    return workspace;
}

} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix size must not be negative");
    }

    const std::size_t elementCount = static_cast<std::size_t>(n) * n;
    if (a.size() != elementCount || b.size() != elementCount) {
        throw std::invalid_argument("Input matrices must have size n * n");
    }
    if (n == 0) {
        return {};
    }

    std::vector<float> c(elementCount);
    CublasWorkspace& workspace = GetWorkspace();
    std::lock_guard<std::mutex> lock(workspace.Mutex());
    workspace.EnsureCapacity(elementCount);

    const std::size_t bytes = elementCount * sizeof(float);
    std::future<std::vector<float>> resultFuture =
        std::async(std::launch::async,
                   [elementCount] { return std::vector<float>(elementCount); });

    if (n >= kStripThreshold) {
        const int rowsPerLane = n / kComputeLaneCount;
        const std::size_t stripElements =
            static_cast<std::size_t>(rowsPerLane) * n;
        const std::size_t stripBytes = stripElements * sizeof(float);

        CheckCuda(cudaMemcpyAsync(workspace.B(), b.data(), bytes,
                                  cudaMemcpyHostToDevice,
                                  workspace.UploadStream()),
                  "cudaMemcpyAsync B");
        CheckCuda(cudaEventRecord(workspace.UploadReady(),
                                  workspace.UploadStream()),
                  "cudaEventRecord B");

        for (int laneIndex = 0; laneIndex < kComputeLaneCount; ++laneIndex) {
            const std::size_t offset =
                static_cast<std::size_t>(laneIndex) * stripElements;
            ComputeLane& lane = workspace.Lane(laneIndex);
            CheckCuda(cudaMemcpyAsync(workspace.A() + offset,
                                      a.data() + offset, stripBytes,
                                      cudaMemcpyHostToDevice, lane.stream),
                      "cudaMemcpyAsync A strip");
            CheckCuda(cudaStreamWaitEvent(lane.stream,
                                          workspace.UploadReady(), 0),
                      "cudaStreamWaitEvent");

            const float alpha = 1.0f;
            const float beta = 0.0f;
            CheckCublas(cublasSgemm(lane.handle,
                                    CUBLAS_OP_N, CUBLAS_OP_N,
                                    n, rowsPerLane, n,
                                    &alpha,
                                    workspace.B(), n,
                                    workspace.A() + offset, n,
                                    &beta,
                                    workspace.C() + offset, n),
                        "cublasSgemm strip");
        }

        c = resultFuture.get();
        for (int laneIndex = 0; laneIndex < kComputeLaneCount; ++laneIndex) {
            const std::size_t offset =
                static_cast<std::size_t>(laneIndex) * stripElements;
            ComputeLane& lane = workspace.Lane(laneIndex);
            CheckCuda(cudaMemcpyAsync(c.data() + offset,
                                      workspace.C() + offset, stripBytes,
                                      cudaMemcpyDeviceToHost, lane.stream),
                      "cudaMemcpyAsync C strip");
        }
        for (int laneIndex = 0; laneIndex < kComputeLaneCount; ++laneIndex) {
            ComputeLane& lane = workspace.Lane(laneIndex);
            CheckCuda(cudaStreamSynchronize(lane.stream),
                      "cudaStreamSynchronize");
        }
        return c;
    }

    ComputeLane& lane = workspace.Lane(0);
    CheckCuda(cudaMemcpyAsync(workspace.A(), a.data(), bytes,
                              cudaMemcpyHostToDevice, lane.stream),
              "cudaMemcpyAsync A");
    CheckCuda(cudaMemcpyAsync(workspace.B(), b.data(), bytes,
                              cudaMemcpyHostToDevice, lane.stream),
              "cudaMemcpyAsync B");

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CheckCublas(cublasSgemm(lane.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                            n, n, n, &alpha,
                            workspace.B(), n, workspace.A(), n,
                            &beta, workspace.C(), n),
                "cublasSgemm");

    c = resultFuture.get();
    CheckCuda(cudaMemcpyAsync(c.data(), workspace.C(), bytes,
                              cudaMemcpyDeviceToHost, lane.stream),
              "cudaMemcpyAsync C");
    CheckCuda(cudaStreamSynchronize(lane.stream),
              "cudaStreamSynchronize");
    return c;
}

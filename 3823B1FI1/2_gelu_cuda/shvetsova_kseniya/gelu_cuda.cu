#include "gelu_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t error = (call);                           \
        if (error != cudaSuccess) {                           \
            throw std::runtime_error(cudaGetErrorString(error)); \
        }                                                     \
    } while (false)

namespace {

constexpr float K1 = -1.5957691216057308f;
constexpr float K2 = -0.0713548162726009f;

constexpr std::size_t CHUNK_SIZE = 1u << 22; // 4M
constexpr int THREADS_PER_BLOCK = 256;
constexpr int STREAM_COUNT = 4;

// GELU
__device__ __forceinline__ float Gelu(float x) {
    return x / (1.0f + __expf(x * (K1 + K2 * x * x)));
}

// Обработка четырёх float за одну итерацию
__global__ void GeluKernel(float* data, std::size_t n) {
    const std::size_t i =
        blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;

    const std::size_t n4 = n / 4;

    if (i < n4) {
        float4 v = reinterpret_cast<float4*>(data)[i];

        v.x = Gelu(v.x);
        v.y = Gelu(v.y);
        v.z = Gelu(v.z);
        v.w = Gelu(v.w);

        reinterpret_cast<float4*>(data)[i] = v;
    }
    else if (i < n4 + n % 4) {
        const std::size_t j = 4 * n4 + (i - n4);
        data[j] = Gelu(data[j]);
    }
}

void LaunchGelu(
    float* data,
    std::size_t n,
    cudaStream_t stream
) {
    const std::size_t workItems = n / 4 + n % 4;

    const int blocks = static_cast<int>(
        (workItems + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK
    );

    GeluKernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(data, n);

    CUDA_CHECK(cudaGetLastError());
}

// Переиспользуемые ресурсы GPU
class DeviceContext {
public:
    float* device = nullptr;
    std::size_t capacity = 0;

    cudaStream_t streams[STREAM_COUNT]{};

    DeviceContext() {
        for (int i = 0; i < STREAM_COUNT; ++i) {
            CUDA_CHECK(cudaStreamCreateWithFlags(
                &streams[i],
                cudaStreamNonBlocking
            ));
        }
    }

    void Reserve(std::size_t n) {
        if (n <= capacity) {
            return;
        }

        float* newDevice = nullptr;

        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&newDevice),
            n * sizeof(float)
        ));

        if (device != nullptr) {
            CUDA_CHECK(cudaFree(device));
        }

        device = newDevice;
        capacity = n;
    }

    void Synchronize() {
        for (int i = 0; i < STREAM_COUNT; ++i) {
            CUDA_CHECK(cudaStreamSynchronize(streams[i]));
        }
    }

    ~DeviceContext() {
        for (int i = 0; i < STREAM_COUNT; ++i) {
            if (streams[i]) {
                cudaStreamSynchronize(streams[i]);
            }
        }

        if (device) {
            cudaFree(device);
        }

        for (int i = 0; i < STREAM_COUNT; ++i) {
            if (streams[i]) {
                cudaStreamDestroy(streams[i]);
            }
        }
    }
};

DeviceContext& GetContext() {
    static DeviceContext context;
    return context;
}

void WaitFor(
    const std::atomic<std::size_t>& counter,
    std::size_t value
) {
    while (counter.load(std::memory_order_acquire) <= value) {
        std::this_thread::yield();
    }
}

} // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    const std::size_t n = input.size();

    if (n == 0) {
        return {};
    }

    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    DeviceContext& ctx = GetContext();
    ctx.Reserve(n);

    const std::size_t bytes = n * sizeof(float);
    const std::size_t chunks =
        (n + CHUNK_SIZE - 1) / CHUNK_SIZE;

    std::vector<float> output;

    bool inputRegistered = false;
    bool outputRegistered = false;

    std::atomic<bool> outputReady{false};
    std::atomic<bool> allocationFailed{false};

    std::atomic<std::size_t> issued{0};
    std::atomic<std::size_t> received{0};

    std::exception_ptr allocationError;

    try {
        // Регистрируем входную память
        CUDA_CHECK(cudaHostRegister(
            const_cast<float*>(input.data()),
            bytes,
            cudaHostRegisterDefault
        ));

        inputRegistered = true;

        // CPU выделяет выходную память параллельно с GPU-вычислениями
        std::thread builder([&]() {
            try {
                output.resize(n);

                CUDA_CHECK(cudaHostRegister(
                    output.data(),
                    bytes,
                    cudaHostRegisterDefault
                ));

                outputRegistered = true;
            }
            catch (...) {
                allocationError = std::current_exception();
                allocationFailed.store(true, std::memory_order_release);
            }

            outputReady.store(true, std::memory_order_release);
        });

        // Отдельный поток возвращает результаты с GPU
        std::thread receiver([&]() {
            WaitFor(
                reinterpret_cast<const std::atomic<std::size_t>&>(issued),
                0
            );

            for (std::size_t c = 0; c < chunks; ++c) {
                WaitFor(issued, c);
                WaitFor(
                    reinterpret_cast<const std::atomic<std::size_t>&>(issued),
                    c
                );

                while (!outputReady.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }

                if (allocationFailed.load(std::memory_order_acquire)) {
                    return;
                }

                const std::size_t offset = c * CHUNK_SIZE;
                const std::size_t currentSize =
                    std::min(CHUNK_SIZE, n - offset);

                const std::size_t currentBytes =
                    currentSize * sizeof(float);

                cudaStream_t stream = ctx.streams[c % STREAM_COUNT];

                CUDA_CHECK(cudaMemcpyAsync(
                    output.data() + offset,
                    ctx.device + offset,
                    currentBytes,
                    cudaMemcpyDeviceToHost,
                    stream
                ));

                received.store(c + 1, std::memory_order_release);
            }
        });

        // Основной поток отправляет данные и запускает вычисления
        for (std::size_t c = 0; c < chunks; ++c) {
            const std::size_t offset = c * CHUNK_SIZE;
            const std::size_t currentSize =
                std::min(CHUNK_SIZE, n - offset);

            const std::size_t currentBytes =
                currentSize * sizeof(float);

            cudaStream_t stream = ctx.streams[c % STREAM_COUNT];

            CUDA_CHECK(cudaMemcpyAsync(
                ctx.device + offset,
                input.data() + offset,
                currentBytes,
                cudaMemcpyHostToDevice,
                stream
            ));

            LaunchGelu(
                ctx.device + offset,
                currentSize,
                stream
            );

            issued.store(c + 1, std::memory_order_release);
        }

        builder.join();
        receiver.join();

        if (allocationFailed.load(std::memory_order_acquire)) {
            ctx.Synchronize();
            std::rethrow_exception(allocationError);
        }

        ctx.Synchronize();

        if (received.load(std::memory_order_acquire) != chunks) {
            throw std::runtime_error("Not all CUDA chunks were received");
        }

        CUDA_CHECK(cudaHostUnregister(output.data()));
        outputRegistered = false;

        CUDA_CHECK(cudaHostUnregister(
            const_cast<float*>(input.data())
        ));

        inputRegistered = false;
    }
    catch (...) {
        ctx.Synchronize();

        if (outputRegistered) {
            cudaHostUnregister(output.data());
        }

        if (inputRegistered) {
            cudaHostUnregister(
                const_cast<float*>(input.data())
            );
        }

        throw;
    }

    return output;
}
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include "gelu_ocl.h"
#include <CL/cl.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace {

// GELU approximation:
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3))).
// tanh(z) is evaluated using exp(-2*abs(z)) to avoid exp overflow.
constexpr char kSource[] = R"CLC(
__kernel void gelu(__global float* data, ulong count) {
    const size_t i = get_global_id(0);
    if (i >= count) {
        return;
    }

    const float x = data[i];
    const float z = 0.7978845608028654f * fma(0.044715f * x * x, x, x);

    const float e = exp(-2.0f * fabs(z));
    const float t = copysign((1.0f - e) / (1.0f + e), z);

    data[i] = (0.5f * x) * (1.0f + t);
}
)CLC";

void Check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " +
                                 std::to_string(status));
    }
}

constexpr size_t kBlock = 1u << 21;
constexpr size_t kDepth = 3;

struct Slot {
    cl_command_queue queue = nullptr;
    cl_mem data = nullptr;
    float* mapped = nullptr;
    size_t size = 0;

    void Map(cl_map_flags flags, cl_bool blocking) {
        cl_int err = CL_SUCCESS;
        mapped = static_cast<float*>(clEnqueueMapBuffer(
            queue, data, blocking, flags, 0, size * sizeof(float),
            0, nullptr, nullptr, &err));
        Check(err, "clEnqueueMapBuffer");
    }

    void Unmap() {
        Check(clEnqueueUnmapMemObject(queue, data, mapped, 0, nullptr, nullptr),
              "clEnqueueUnmapMemObject");
        mapped = nullptr;
    }

    ~Slot() {
        if (mapped != nullptr && queue != nullptr && data != nullptr) {
            clEnqueueUnmapMemObject(queue, data, mapped, 0, nullptr, nullptr);
        }
        if (queue != nullptr) {
            clFinish(queue);
        }
        if (data != nullptr) {
            clReleaseMemObject(data);
        }
        if (queue != nullptr) {
            clReleaseCommandQueue(queue);
        }
    }

    Slot() = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
};

struct State {
    int platform;
    cl_context context = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    std::array<Slot, kDepth> slots;

    explicit State(int index) : platform(index) {}

    State(const State&) = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (kernel != nullptr) {
            clReleaseKernel(kernel);
        }
        if (program != nullptr) {
            clReleaseProgram(program);
        }
        if (context != nullptr) {
            clReleaseContext(context);
        }
    }

    void Init() {
        cl_uint platform_count = 0;
        Check(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs");

        if (platform < 0 || static_cast<cl_uint>(platform) >= platform_count) {
            throw std::out_of_range("Invalid OpenCL platform index");
        }

        std::vector<cl_platform_id> platforms(platform_count);
        Check(clGetPlatformIDs(platform_count, platforms.data(), nullptr),
              "clGetPlatformIDs");

        cl_device_id gpu = nullptr;
        Check(clGetDeviceIDs(platforms[platform], CL_DEVICE_TYPE_GPU,
                             1, &gpu, nullptr),
              "clGetDeviceIDs");

        const cl_context_properties properties[] = {
            CL_CONTEXT_PLATFORM,
            reinterpret_cast<cl_context_properties>(platforms[platform]),
            0
        };

        cl_int err = CL_SUCCESS;
        context = clCreateContext(properties, 1, &gpu, nullptr, nullptr, &err);
        Check(err, "clCreateContext");

        for (auto& slot : slots) {
            slot.queue = clCreateCommandQueue(context, gpu, 0, &err);
            Check(err, "clCreateCommandQueue");

            slot.data = clCreateBuffer(
                context,
                CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                kBlock * sizeof(float),
                nullptr,
                &err);
            Check(err, "clCreateBuffer");
        }

        const char* source = kSource;
        program = clCreateProgramWithSource(context, 1, &source, nullptr, &err);
        Check(err, "clCreateProgramWithSource");

        err = clBuildProgram(program, 1, &gpu, nullptr, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(program, gpu, CL_PROGRAM_BUILD_LOG,
                                  0, nullptr, &log_size);

            std::string log(log_size, '\0');
            if (log_size != 0) {
                clGetProgramBuildInfo(program, gpu, CL_PROGRAM_BUILD_LOG,
                                      log_size, log.data(), nullptr);
            }

            throw std::runtime_error("clBuildProgram failed: " + log);
        }

        kernel = clCreateKernel(program, "gelu", &err);
        Check(err, "clCreateKernel");
    }

    void Submit(Slot& slot, const float* input, size_t count) {
        const cl_ulong kernel_count = static_cast<cl_ulong>(count);

        Check(clSetKernelArg(kernel, 0, sizeof(slot.data), &slot.data),
              "clSetKernelArg");
        Check(clSetKernelArg(kernel, 1, sizeof(kernel_count), &kernel_count),
              "clSetKernelArg");

        slot.size = count;

        slot.Map(CL_MAP_WRITE_INVALIDATE_REGION, CL_TRUE);
        std::memcpy(slot.mapped, input, count * sizeof(float));
        slot.Unmap();

        constexpr size_t local_size = 256;
        const size_t global_size =
            ((count + local_size - 1) / local_size) * local_size;

        Check(clEnqueueNDRangeKernel(
                  slot.queue, kernel, 1, nullptr,
                  &global_size, &local_size, 0, nullptr, nullptr),
              "clEnqueueNDRangeKernel");

        // Enqueue the read map after the kernel. The host reads it only
        // after clFinish() in the result-collection stage.
        slot.Map(CL_MAP_READ, CL_FALSE);
        Check(clFlush(slot.queue), "clFlush");
    }
};

void HintHugePages(std::vector<float>& output) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr std::uintptr_t huge_page_size = 2u << 20;
    const auto base = reinterpret_cast<std::uintptr_t>(output.data());
    const auto begin =
        (base + huge_page_size - 1) & ~(huge_page_size - 1);
    const auto end =
        (base + output.capacity() * sizeof(float)) & ~(huge_page_size - 1);

    if (base != 0 && begin < end) {
        (void)madvise(reinterpret_cast<void*>(begin),
                      end - begin, MADV_HUGEPAGE);
    }
#else
    (void)output;
#endif
}

} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const size_t n = input.size();
    if (n == 0) {
        return {};
    }

    // OpenCL objects are initialized once per calling thread and platform.
    static thread_local std::unique_ptr<State> state;

    if (!state || state->platform != platform) {
        auto new_state = std::make_unique<State>(platform);
        new_state->Init();
        state = std::move(new_state);
    }

    std::vector<float> result;
    result.reserve(n);
    HintHugePages(result);

    const size_t block_count = 1 + (n - 1) / kBlock;

    try {
        // Three slots allow host transfers and device computation to overlap.
        for (size_t i = 0; i < block_count + kDepth; ++i) {
            Slot& slot = state->slots[i % kDepth];

            if (i >= kDepth) {
                Check(clFinish(slot.queue), "clFinish");
                result.insert(result.end(), slot.mapped,
                              slot.mapped + slot.size);
                slot.Unmap();
            }

            if (i < block_count) {
                const size_t offset = i * kBlock;
                const size_t count = std::min(n - offset, kBlock);
                state->Submit(slot, input.data() + offset, count);
            }
        }

        return result;
    } catch (...) {
        // Release potentially queued OpenCL work and recreate state next call.
        state.reset();
        throw;
    }
}

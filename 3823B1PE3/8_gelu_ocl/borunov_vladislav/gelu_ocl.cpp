#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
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

constexpr char kSource[] = R"CLC(
__kernel void gelu(__global float* data, ulong count) {
    const size_t i = get_global_id(0);
    if (i >= count) return;
    const float x = data[i];
    // Use the specified tanh approximation without relaxed math or exp overflow.
    const float z = 0.7978845608028654f * fma(0.044715f * x * x, x, x);
    data[i] = (0.5f * x) * (1.0f + tanh(z));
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
        cl_int err;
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
        if (mapped) clEnqueueUnmapMemObject(queue, data, mapped, 0, nullptr, nullptr);
        if (queue) clFinish(queue);
        if (data) clReleaseMemObject(data);
        if (queue) clReleaseCommandQueue(queue);
    }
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
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (context) clReleaseContext(context);
    }

    void Init() {
        cl_uint count = 0;
        Check(clGetPlatformIDs(0, nullptr, &count), "clGetPlatformIDs");
        if (platform < 0 || static_cast<cl_uint>(platform) >= count)
            throw std::out_of_range("Invalid OpenCL platform");
        std::vector<cl_platform_id> ids(count);
        Check(clGetPlatformIDs(count, ids.data(), nullptr), "clGetPlatformIDs");
        cl_device_id gpu;
        Check(clGetDeviceIDs(ids[platform], CL_DEVICE_TYPE_GPU, 1, &gpu, nullptr),
              "clGetDeviceIDs");
        const cl_context_properties props[] = {
            CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(ids[platform]), 0};
        cl_int err;
        context = clCreateContext(props, 1, &gpu, nullptr, nullptr, &err);
        Check(err, "clCreateContext");
        for (auto& slot : slots) {
            slot.queue = clCreateCommandQueue(context, gpu, 0, &err);
            Check(err, "clCreateCommandQueue");
            slot.data = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                                       kBlock * sizeof(float), nullptr, &err);
            Check(err, "clCreateBuffer");
        }
        const char* src = kSource;
        program = clCreateProgramWithSource(context, 1, &src, nullptr, &err);
        Check(err, "clCreateProgramWithSource");
        err = clBuildProgram(program, 1, &gpu, nullptr, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t bytes = 0;
            clGetProgramBuildInfo(program, gpu, CL_PROGRAM_BUILD_LOG, 0, nullptr, &bytes);
            std::string log(bytes, '\0');
            if (bytes) clGetProgramBuildInfo(program, gpu, CL_PROGRAM_BUILD_LOG,
                                             bytes, log.data(), nullptr);
            throw std::runtime_error("clBuildProgram failed: " + log);
        }
        kernel = clCreateKernel(program, "gelu", &err);
        Check(err, "clCreateKernel");
    }

    void Submit(Slot& slot, const float* input, size_t n) {
        const cl_ulong count = n;
        Check(clSetKernelArg(kernel, 0, sizeof(slot.data), &slot.data), "clSetKernelArg");
        Check(clSetKernelArg(kernel, 1, sizeof(count), &count), "clSetKernelArg");
        slot.size = n;
        slot.Map(CL_MAP_WRITE_INVALIDATE_REGION, CL_TRUE);
        std::memcpy(slot.mapped, input, n * sizeof(float));
        slot.Unmap();
        constexpr size_t local = 256;
        const size_t global = (n + local - 1) / local * local;
        Check(clEnqueueNDRangeKernel(slot.queue, kernel, 1, nullptr, &global, &local,
                                     0, nullptr, nullptr), "clEnqueueNDRangeKernel");
        slot.Map(CL_MAP_READ, CL_FALSE);
        Check(clFlush(slot.queue), "clFlush");
    }
};

void HintHugePages(std::vector<float>& output) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr std::uintptr_t page = 2u << 20;
    const auto base = reinterpret_cast<std::uintptr_t>(output.data());
    const auto begin = (base + page - 1) & ~(page - 1);
    const auto end = (base + output.capacity() * sizeof(float)) & ~(page - 1);
    if (base && begin < end)
        (void)madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
#else
    (void)output;
#endif
}

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const size_t n = input.size();
    if (!n) return {};
    static thread_local std::unique_ptr<State> state;
    if (!state || state->platform != platform) {
        auto next = std::make_unique<State>(platform);
        next->Init();
        state = std::move(next);
    }
    std::vector<float> result;
    result.reserve(n);
    HintHugePages(result);
    const size_t blocks = (n + kBlock - 1) / kBlock;
    try {
        for (size_t i = 0; i < blocks + kDepth; ++i) {
            Slot& slot = state->slots[i % kDepth];
            if (i >= kDepth) {
                Check(clFinish(slot.queue), "clFinish");
                result.insert(result.end(), slot.mapped, slot.mapped + slot.size);
                slot.Unmap();
            }
            if (i < blocks) {
                const size_t offset = i * kBlock;
                state->Submit(slot, input.data() + offset, std::min(n - offset, kBlock));
            }
        }
        return result;
    } catch (...) {
        state.reset();
        throw;
    }
}

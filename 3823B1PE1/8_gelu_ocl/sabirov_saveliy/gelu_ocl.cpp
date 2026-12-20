#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <map>
#include <future>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <cstdint>
#include <sys/mman.h>
#endif

namespace {
std::vector<float> makeOutput(size_t count) {
    std::vector<float> result;
    result.reserve(count);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Advise only whole huge pages inside the allocation, before first touch.
    constexpr std::uintptr_t page = 2u << 20;
    const auto ptr = reinterpret_cast<std::uintptr_t>(result.data());
    const auto begin = (ptr + page - 1) & ~(page - 1);
    const auto end = (ptr + count * sizeof(float)) & ~(page - 1);
    if (end > begin)
        madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
#endif
    result.resize(count);
    return result;
}

constexpr char source[] = R"CLC(
__kernel void gelu(__global float* data, ulong count) {
    size_t i = get_global_id(0);
    if (i >= count) return;
    float x = data[i];
    float u = -1.5957691216f * x * fma(0.044715f, x*x, 1.0f);
    data[i] = x / (1.0f + native_exp(u));
}
)CLC";

void check(cl_int status) {
    if (status != CL_SUCCESS)
        throw std::runtime_error("OpenCL error " + std::to_string(status));
}

template <class T, auto Release> struct Handle {
    T value = nullptr;
    ~Handle() {
        if (value)
            Release(value);
    }
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

struct Workspace {
    Handle<cl_context, clReleaseContext> context;
    Handle<cl_command_queue, clReleaseCommandQueue> queue;
    Handle<cl_program, clReleaseProgram> program;
    Handle<cl_kernel, clReleaseKernel> kernel;
    Handle<cl_mem, clReleaseMemObject> buffer;
    size_t capacity = 0;

    explicit Workspace(int platform) {
        cl_uint count;
        check(clGetPlatformIDs(0, nullptr, &count));
        if (platform < 0 || cl_uint(platform) >= count)
            throw std::invalid_argument("Invalid OpenCL platform");
        std::vector<cl_platform_id> platforms(count);
        check(clGetPlatformIDs(count, platforms.data(), nullptr));
        cl_device_id device;
        check(clGetDeviceIDs(platforms[platform], CL_DEVICE_TYPE_GPU, 1, &device, nullptr));
        cl_int status;
        context.value = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
        check(status);
        queue.value = clCreateCommandQueue(context.value, device, 0, &status);
        check(status);
        const char* text = source;
        program.value = clCreateProgramWithSource(context.value, 1, &text, nullptr, &status);
        check(status);
        check(clBuildProgram(program.value, 1, &device, nullptr, nullptr, nullptr));
        kernel.value = clCreateKernel(program.value, "gelu", &status);
        check(status);
    }

    void reserve(size_t bytes) {
        if (bytes <= capacity)
            return;
        cl_int status;
        auto next = clCreateBuffer(context.value, CL_MEM_READ_WRITE, bytes, nullptr, &status);
        check(status);
        if (buffer.value)
            clReleaseMemObject(buffer.value);
        buffer.value = next;
        capacity = bytes;
    }
};
} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty())
        return {};
    thread_local std::map<int, Workspace> workspaces;
    auto& w = workspaces.try_emplace(platform, platform).first->second;
    const size_t bytes = input.size() * sizeof(float);
    w.reserve(bytes);
    const cl_ulong count = input.size();
    const size_t global = input.size();
    check(clSetKernelArg(w.kernel.value, 0, sizeof(cl_mem), &w.buffer.value));
    check(clSetKernelArg(w.kernel.value, 1, sizeof(count), &count));
    // Initializing the host result can overlap the upload and kernel.
    auto output = std::async(bytes >= (4u << 20) ? std::launch::async : std::launch::deferred,
                             [size = input.size()] { return makeOutput(size); });
    check(clEnqueueWriteBuffer(w.queue.value, w.buffer.value, CL_TRUE, 0, bytes, input.data(), 0,
                               nullptr, nullptr));
    check(clEnqueueNDRangeKernel(w.queue.value, w.kernel.value, 1, nullptr, &global, nullptr, 0, nullptr,
                                 nullptr));
    check(clFlush(w.queue.value));
    auto result = output.get();
    check(clEnqueueReadBuffer(w.queue.value, w.buffer.value, CL_TRUE, 0, bytes, result.data(), 0,
                              nullptr, nullptr));
    return result;
}

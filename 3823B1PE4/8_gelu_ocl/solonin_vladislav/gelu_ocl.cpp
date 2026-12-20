#include "gelu_ocl.h"

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>

namespace {
constexpr char Source[] = R"CLC(
__kernel void gelu(__global float* values) {
    const size_t i = get_global_id(0);
    const float x = values[i];
    const float z = 1.5957691216f * x * fma(0.044715f * x, x, 1.0f);
    const float e = exp(-fabs(z));
    values[i] = x * (z >= 0.0f ? 1.0f : e) / (1.0f + e);
}
)CLC";

void check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

template<typename Handle, cl_int (CL_API_CALL *Release)(Handle)>
struct Deleter {
    void operator()(Handle handle) const { Release(handle); }
};

template<typename Handle, cl_int (CL_API_CALL *Release)(Handle)>
using Unique = std::unique_ptr<std::remove_pointer_t<Handle>, Deleter<Handle, Release>>;

struct GeluKernel {
    Unique<cl_context, clReleaseContext> context;
    Unique<cl_command_queue, clReleaseCommandQueue> queue;
    Unique<cl_program, clReleaseProgram> program;
    Unique<cl_kernel, clReleaseKernel> kernel;

    explicit GeluKernel(int platform) {
        cl_uint count = 0;
        check(clGetPlatformIDs(0, nullptr, &count), "clGetPlatformIDs");
        if (platform < 0 || static_cast<cl_uint>(platform) >= count) {
            throw std::out_of_range("OpenCL platform index");
        }
        std::vector<cl_platform_id> platforms(count);
        check(clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");
        cl_device_id device = nullptr;
        check(clGetDeviceIDs(platforms[platform], CL_DEVICE_TYPE_GPU, 1, &device, nullptr),
              "clGetDeviceIDs");

        cl_int status;
        const cl_context_properties properties[] = {
            CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platforms[platform]), 0
        };
        context.reset(clCreateContext(properties, 1, &device, nullptr, nullptr, &status));
        check(status, "clCreateContext");
        queue.reset(clCreateCommandQueue(context.get(), device, 0, &status));
        check(status, "clCreateCommandQueue");
        const char* source = Source;
        program.reset(clCreateProgramWithSource(context.get(), 1, &source, nullptr, &status));
        check(status, "clCreateProgramWithSource");

        status = clBuildProgram(program.get(), 1, &device, nullptr, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            std::size_t length = 0;
            clGetProgramBuildInfo(program.get(), device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length);
            std::string log(length, '\0');
            if (length != 0) {
                clGetProgramBuildInfo(program.get(), device, CL_PROGRAM_BUILD_LOG,
                                      length, log.data(), nullptr);
                if (log.back() == '\0') log.pop_back();
            }
            throw std::runtime_error("clBuildProgram failed: " + std::to_string(status) + "\n" + log);
        }
        kernel.reset(clCreateKernel(program.get(), "gelu", &status));
        check(status, "clCreateKernel");
    }
};
} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) return {};

    // Kernel arguments are mutable, so every host thread keeps its own kernel.
    static thread_local std::unordered_map<int, GeluKernel> kernels;
    auto& state = kernels.try_emplace(platform, platform).first->second;

    const std::size_t count = input.size();
    const std::size_t bytes = count * sizeof(float);
    std::vector<float> output(count);
    cl_int status;
    const Unique<cl_mem, clReleaseMemObject> buffer(
        clCreateBuffer(state.context.get(), CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes,
                       const_cast<float*>(input.data()), &status));
    check(status, "clCreateBuffer");

    const cl_mem arg = buffer.get();
    check(clSetKernelArg(state.kernel.get(), 0, sizeof(arg), &arg), "clSetKernelArg");
    check(clEnqueueNDRangeKernel(state.queue.get(), state.kernel.get(), 1, nullptr, &count,
                                nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
    check(clEnqueueReadBuffer(state.queue.get(), arg, CL_TRUE, 0, bytes, output.data(),
                              0, nullptr, nullptr), "clEnqueueReadBuffer");
    return output;
}

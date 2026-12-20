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

namespace {
constexpr char source[] = R"CLC(
__kernel void gelu(__global float* values) {
    const size_t i = get_global_id(0);
    const float x = values[i];
    const float arg = 0.7978845608f * x * (1.0f + 0.044715f * x * x);
    values[i] = 0.5f * x * (1.0f + tanh(arg));
}
)CLC";

void check(cl_int status) {
    if (status != CL_SUCCESS)
        throw std::runtime_error("OpenCL error " + std::to_string(status));
}

template<class T, auto release>
using Resource = std::unique_ptr<std::remove_pointer_t<T>, decltype(release)>;

struct Runtime {
    int platform;
    Resource<cl_context, clReleaseContext> context{nullptr, clReleaseContext};
    Resource<cl_command_queue, clReleaseCommandQueue> queue{nullptr, clReleaseCommandQueue};
    Resource<cl_program, clReleaseProgram> program{nullptr, clReleaseProgram};
    Resource<cl_kernel, clReleaseKernel> kernel{nullptr, clReleaseKernel};

    explicit Runtime(int index) : platform(index) {
        cl_uint count = 0;
        check(clGetPlatformIDs(0, nullptr, &count));
        if (index < 0 || static_cast<cl_uint>(index) >= count)
            throw std::out_of_range("Invalid OpenCL platform");
        std::vector<cl_platform_id> platforms(count);
        check(clGetPlatformIDs(count, platforms.data(), nullptr));
        cl_device_id device;
        check(clGetDeviceIDs(platforms[index], CL_DEVICE_TYPE_GPU, 1, &device, nullptr));

        cl_int status;
        context.reset(clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status));
        check(status);
        queue.reset(clCreateCommandQueue(context.get(), device, 0, &status));
        check(status);
        const char* code = source;
        program.reset(clCreateProgramWithSource(context.get(), 1, &code, nullptr, &status));
        check(status);
        check(clBuildProgram(program.get(), 1, &device, nullptr, nullptr, nullptr));
        kernel.reset(clCreateKernel(program.get(), "gelu", &status));
        check(status);
    }
};
}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) return {};
    static thread_local std::unique_ptr<Runtime> runtime;
    if (!runtime || runtime->platform != platform)
        runtime = std::make_unique<Runtime>(platform);

    const size_t bytes = input.size() * sizeof(float);
    cl_int status;
    cl_mem data = clCreateBuffer(runtime->context.get(), CL_MEM_READ_WRITE, bytes, nullptr, &status);
    check(status);
    Resource<cl_mem, clReleaseMemObject> buffer(data, clReleaseMemObject);
    const auto queue = runtime->queue.get();
    const auto kernel = runtime->kernel.get();
    check(clEnqueueWriteBuffer(queue, data, CL_TRUE, 0, bytes, input.data(), 0, nullptr, nullptr));
    check(clSetKernelArg(kernel, 0, sizeof(data), &data));
    const size_t size = input.size();
    check(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &size, nullptr, 0, nullptr, nullptr));
    std::vector<float> result(size);
    check(clEnqueueReadBuffer(queue, data, CL_TRUE, 0, bytes, result.data(), 0, nullptr, nullptr));
    return result;
}

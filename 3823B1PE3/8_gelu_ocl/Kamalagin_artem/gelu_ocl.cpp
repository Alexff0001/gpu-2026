#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <map>
#include <stdexcept>
#include <string>

namespace {

constexpr char source[] = R"CLC(
__kernel void gelu(__global float* values) {
    const size_t i = get_global_id(0);
    const float x = values[i];
    const float t = 1.59576912f * x * (1.0f + 0.044715f * x * x);
    values[i] = x / (1.0f + exp(-t));
}
)CLC";

void check(cl_int status) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error("OpenCL error " + std::to_string(status));
    }
}

template<typename Handle, auto release>
struct Object {
    Handle value = nullptr;
    Object() = default;
    Object(const Object&) = delete;
    Object& operator=(const Object&) = delete;
    ~Object() { if (value) release(value); }
};

struct Runtime {
    Object<cl_context, clReleaseContext> context;
    Object<cl_command_queue, clReleaseCommandQueue> queue;
    Object<cl_program, clReleaseProgram> program;
    Object<cl_kernel, clReleaseKernel> kernel;

    explicit Runtime(int index) {
        cl_uint count = 0;
        check(clGetPlatformIDs(0, nullptr, &count));
        if (index < 0 || static_cast<cl_uint>(index) >= count) {
            throw std::out_of_range("Unknown OpenCL platform");
        }
        std::vector<cl_platform_id> platforms(count);
        check(clGetPlatformIDs(count, platforms.data(), nullptr));
        cl_device_id device;
        check(clGetDeviceIDs(platforms[index], CL_DEVICE_TYPE_GPU, 1, &device, nullptr));

        cl_int status;
        context.value = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
        check(status);
        queue.value = clCreateCommandQueue(context.value, device, 0, &status);
        check(status);
        const char* text = source;
        program.value = clCreateProgramWithSource(context.value, 1, &text, nullptr, &status);
        check(status);
        status = clBuildProgram(program.value, 1, &device, nullptr, nullptr, nullptr);
        if (status == CL_BUILD_PROGRAM_FAILURE) {
            std::size_t size = 0;
            check(clGetProgramBuildInfo(program.value, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size));
            std::string log(size, '\0');
            check(clGetProgramBuildInfo(program.value, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr));
            throw std::runtime_error("OpenCL build failed: " + log);
        }
        check(status);
        kernel.value = clCreateKernel(program.value, "gelu", &status);
        check(status);
    }
};

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) return {};
    thread_local std::map<int, Runtime> runtimes;
    auto& runtime = runtimes.try_emplace(platform, platform).first->second;

    const std::size_t count = input.size();
    const std::size_t bytes = count * sizeof(float);
    cl_int status;
    Object<cl_mem, clReleaseMemObject> buffer;
    buffer.value = clCreateBuffer(runtime.context.value, CL_MEM_READ_WRITE, bytes, nullptr, &status);
    check(status);
    check(clEnqueueWriteBuffer(runtime.queue.value, buffer.value, CL_TRUE, 0, bytes,
                               input.data(), 0, nullptr, nullptr));
    check(clSetKernelArg(runtime.kernel.value, 0, sizeof(cl_mem), &buffer.value));
    check(clEnqueueNDRangeKernel(runtime.queue.value, runtime.kernel.value, 1, nullptr,
                                 &count, nullptr, 0, nullptr, nullptr));

    std::vector<float> result(count);
    check(clEnqueueReadBuffer(runtime.queue.value, buffer.value, CL_TRUE, 0, bytes,
                              result.data(), 0, nullptr, nullptr));
    return result;
}

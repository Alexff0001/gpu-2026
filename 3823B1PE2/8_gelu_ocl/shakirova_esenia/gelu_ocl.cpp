#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
constexpr char Source[] = R"CLC(
    __kernel void gelu(__global const float* input, __global float* output) {
        size_t index = get_global_id(0);
        float x = input[index];
        float z = 1.5957691216f * x * (1.0f + 0.044715f * x * x);
        output[index] = x / (1.0f + exp(-z));
    }
)CLC";

void Check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}

template <class Handle, auto Release>
struct Releaser {
    void operator()(Handle handle) const noexcept { Release(handle); }
};

template <class Handle, auto Release>
using Object = std::unique_ptr<std::remove_pointer_t<Handle>, Releaser<Handle, Release>>;
}

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) return {};
    cl_uint platform_count = 0;
    Check(clGetPlatformIDs(0, nullptr, &platform_count), "List OpenCL platforms");
    if (platform < 0 || static_cast<cl_uint>(platform) >= platform_count)
        throw std::invalid_argument("Invalid OpenCL platform");
    std::vector<cl_platform_id> platforms(platform_count);
    Check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "Read OpenCL platforms");
    cl_device_id device;
    Check(clGetDeviceIDs(platforms[platform], CL_DEVICE_TYPE_GPU, 1, &device, nullptr),
          "Select OpenCL GPU");
    cl_int status;
    Object<cl_context, clReleaseContext> context(
        clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status));
    Check(status, "Create OpenCL context");
    Object<cl_command_queue, clReleaseCommandQueue> queue(
        clCreateCommandQueue(context.get(), device, 0, &status));
    Check(status, "Create OpenCL command queue");
    const char* source = Source;
    Object<cl_program, clReleaseProgram> program(
        clCreateProgramWithSource(context.get(), 1, &source, nullptr, &status));
    Check(status, "Create GELU program");
    Check(clBuildProgram(program.get(), 1, &device, nullptr, nullptr, nullptr), "Build GELU program");
    Object<cl_kernel, clReleaseKernel> kernel(clCreateKernel(program.get(), "gelu", &status));
    Check(status, "Create GELU kernel");
    auto count = input.size();
    auto bytes = count * sizeof(float);
    Object<cl_mem, clReleaseMemObject> input_buffer(clCreateBuffer(
        context.get(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes,
        const_cast<float*>(input.data()), &status));
    Check(status, "Create input buffer");
    Object<cl_mem, clReleaseMemObject> output_buffer(
        clCreateBuffer(context.get(), CL_MEM_WRITE_ONLY, bytes, nullptr, &status));
    Check(status, "Create output buffer");
    cl_mem in = input_buffer.get();
    cl_mem out = output_buffer.get();
    Check(clSetKernelArg(kernel.get(), 0, sizeof(in), &in), "Set input argument");
    Check(clSetKernelArg(kernel.get(), 1, sizeof(out), &out), "Set output argument");
    Check(clEnqueueNDRangeKernel(queue.get(), kernel.get(), 1, nullptr, &count,
                               nullptr, 0, nullptr, nullptr), "Run GELU kernel");
    std::vector<float> result(count);
    Check(clEnqueueReadBuffer(queue.get(), out, CL_TRUE, 0, bytes, result.data(),
                              0, nullptr, nullptr), "Read GELU output");
    return result;
}

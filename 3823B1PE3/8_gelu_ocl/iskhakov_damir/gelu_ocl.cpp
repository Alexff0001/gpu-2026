#include "gelu_ocl.h"

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include <CL/cl.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr char kKernelSource[] = R"CLC(
__kernel void gelu_kernel(__global const float* input,
                          __global float* output,
                          const ulong elementCount)
{
    const size_t gid = get_global_id(0);
    if (gid >= elementCount) {
        return;
    }

    const float x = input[gid];
    const float z = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    output[gid] = x / (1.0f + exp(-2.0f * z));
}
)CLC";

void CheckClStatus(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": OpenCL error " +
                                 std::to_string(status));
    }
}

struct GpuEnvironment {
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem inputBuffer = nullptr;
    cl_mem outputBuffer = nullptr;
    std::size_t bufferCapacity = 0;
    int platformIndex = -1;

    ~GpuEnvironment() { Release(); }

    void Release() {
        if (inputBuffer) clReleaseMemObject(inputBuffer);
        if (outputBuffer) clReleaseMemObject(outputBuffer);
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
        inputBuffer = outputBuffer = nullptr;
        kernel = nullptr;
        program = nullptr;
        queue = nullptr;
        context = nullptr;
        platformIndex = -1;
    }
};

void BuildEnvironment(GpuEnvironment& env, int platformIndex) {
    cl_uint platformCount = 0;
    CheckClStatus(clGetPlatformIDs(0, nullptr, &platformCount),
                  "clGetPlatformIDs");
    if (platformIndex < 0 ||
        static_cast<unsigned>(platformIndex) >= platformCount) {
        throw std::runtime_error("platform index out of range: " +
                                 std::to_string(platformIndex));
    }
    std::vector<cl_platform_id> platforms(platformCount);
    CheckClStatus(clGetPlatformIDs(platformCount, platforms.data(), nullptr),
                  "clGetPlatformIDs");

    cl_device_id device = nullptr;
    CheckClStatus(clGetDeviceIDs(platforms[platformIndex], CL_DEVICE_TYPE_GPU,
                                 1, &device, nullptr),
                  "clGetDeviceIDs");

    cl_context_properties properties[] = {
        CL_CONTEXT_PLATFORM,
        reinterpret_cast<cl_context_properties>(platforms[platformIndex]),
        0};

    cl_int status = CL_SUCCESS;
    env.context = clCreateContext(properties, 1, &device, nullptr, nullptr,
                                  &status);
    CheckClStatus(status, "clCreateContext");
    env.queue = clCreateCommandQueue(env.context, device, 0, &status);
    CheckClStatus(status, "clCreateCommandQueue");

    const char* code = kKernelSource;
    env.program = clCreateProgramWithSource(env.context, 1, &code, nullptr,
                                            &status);
    CheckClStatus(status, "clCreateProgramWithSource");
    status = clBuildProgram(env.program, 1, &device, nullptr, nullptr, nullptr);
    if (status != CL_SUCCESS) {
        std::size_t logSize = 0;
        clGetProgramBuildInfo(env.program, device, CL_PROGRAM_BUILD_LOG, 0,
                              nullptr, &logSize);
        std::string log(logSize, '\0');
        clGetProgramBuildInfo(env.program, device, CL_PROGRAM_BUILD_LOG,
                              logSize, log.data(), nullptr);
        throw std::runtime_error("clBuildProgram failed: " + log);
    }
    env.kernel = clCreateKernel(env.program, "gelu_kernel", &status);
    CheckClStatus(status, "clCreateKernel");
    env.platformIndex = platformIndex;
}

GpuEnvironment& GetEnvironment(int platformIndex) {
    static GpuEnvironment environment;
    if (environment.platformIndex != platformIndex) {
        environment.Release();
        BuildEnvironment(environment, platformIndex);
    }
    return environment;
}

void EnsureBuffers(GpuEnvironment& env, std::size_t elementCount) {
    if (elementCount <= env.bufferCapacity) {
        return;
    }
    if (env.inputBuffer) clReleaseMemObject(env.inputBuffer);
    if (env.outputBuffer) clReleaseMemObject(env.outputBuffer);
    cl_int status = CL_SUCCESS;
    env.inputBuffer = clCreateBuffer(env.context, CL_MEM_READ_ONLY,
                                     elementCount * sizeof(float), nullptr,
                                     &status);
    CheckClStatus(status, "clCreateBuffer(input)");
    env.outputBuffer = clCreateBuffer(env.context, CL_MEM_WRITE_ONLY,
                                      elementCount * sizeof(float), nullptr,
                                      &status);
    CheckClStatus(status, "clCreateBuffer(output)");
    env.bufferCapacity = elementCount;
}


}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const std::size_t elementCount = input.size();
    if (elementCount == 0) {
        return {};
    }

    GpuEnvironment& env = GetEnvironment(platform);
    EnsureBuffers(env, elementCount);

    const std::size_t byteCount = elementCount * sizeof(float);
    const cl_ulong countArg = static_cast<cl_ulong>(elementCount);

    CheckClStatus(clEnqueueWriteBuffer(env.queue, env.inputBuffer, CL_FALSE, 0,
                                       byteCount, input.data(), 0, nullptr,
                                       nullptr),
                  "clEnqueueWriteBuffer");
    CheckClStatus(clSetKernelArg(env.kernel, 0, sizeof(cl_mem),
                                 &env.inputBuffer),
                  "clSetKernelArg(0)");
    CheckClStatus(clSetKernelArg(env.kernel, 1, sizeof(cl_mem),
                                 &env.outputBuffer),
                  "clSetKernelArg(1)");
    CheckClStatus(clSetKernelArg(env.kernel, 2, sizeof(cl_ulong), &countArg),
                  "clSetKernelArg(2)");

    const std::size_t localSize = 256;
    const std::size_t globalSize =
        ((elementCount + localSize - 1) / localSize) * localSize;
    CheckClStatus(clEnqueueNDRangeKernel(env.queue, env.kernel, 1, nullptr,
                                         &globalSize, &localSize, 0, nullptr,
                                         nullptr),
                  "clEnqueueNDRangeKernel");

    std::vector<float> result(elementCount);
    CheckClStatus(clEnqueueReadBuffer(env.queue, env.outputBuffer, CL_FALSE, 0,
                                      byteCount, result.data(), 0, nullptr,
                                      nullptr),
                  "clEnqueueReadBuffer");
    CheckClStatus(clFinish(env.queue), "clFinish");

    return result;
}

#define CL_TARGET_OPENCL_VERSION 120

#include "gelu_ocl.h"
#include <CL/cl.h>

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

constexpr const char* kernel_source = R"CLC(
__kernel void gelu(__global float* data, const ulong n) {
    size_t i = get_global_id(0);
    if (i >= n) return;

    float x = data[i];
    float t = 0.7978845608f *
              (x + 0.044715f * x * x * x);

    float e = exp(-2.0f * fabs(t));

    data[i] = t >= 0.0f
        ? x / (1.0f + e)
        : x * e / (1.0f + e);
}
)CLC";

void Check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) + ": " +
            std::to_string(status));
    }
}

struct OpenCLState {
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem buffer = nullptr;
    std::size_t capacity = 0;

    ~OpenCLState() {
        if (buffer) clReleaseMemObject(buffer);
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }

    void Initialize(int platform_index) {
        cl_uint count = 0;
        Check(clGetPlatformIDs(0, nullptr, &count),
              "clGetPlatformIDs");

        if (platform_index < 0 ||
            static_cast<cl_uint>(platform_index) >= count)
            throw std::invalid_argument("Invalid platform");

        std::vector<cl_platform_id> platforms(count);
        Check(clGetPlatformIDs(count, platforms.data(), nullptr),
              "clGetPlatformIDs");

        cl_device_id device = nullptr;
        Check(clGetDeviceIDs(
                  platforms[platform_index], CL_DEVICE_TYPE_GPU,
                  1, &device, nullptr),
              "clGetDeviceIDs");

        cl_int error;
        context = clCreateContext(
            nullptr, 1, &device, nullptr, nullptr, &error);
        Check(error, "clCreateContext");

        queue = clCreateCommandQueue(context, device, 0, &error);
        Check(error, "clCreateCommandQueue");

        const char* source = kernel_source;
        program = clCreateProgramWithSource(
            context, 1, &source, nullptr, &error);
        Check(error, "clCreateProgramWithSource");

        error = clBuildProgram(
            program, 1, &device, nullptr, nullptr, nullptr);

        if (error != CL_SUCCESS) {
            std::size_t size = 0;
            clGetProgramBuildInfo(
                program, device, CL_PROGRAM_BUILD_LOG,
                0, nullptr, &size);

            std::string log(size, '\0');
            if (size)
                clGetProgramBuildInfo(
                    program, device, CL_PROGRAM_BUILD_LOG,
                    size, log.data(), nullptr);

            throw std::runtime_error(log);
        }

        kernel = clCreateKernel(program, "gelu", &error);
        Check(error, "clCreateKernel");
    }

    void EnsureCapacity(std::size_t bytes) {
        if (capacity >= bytes) return;

        cl_int error;
        cl_mem next = clCreateBuffer(
            context, CL_MEM_READ_WRITE, bytes, nullptr, &error);
        Check(error, "clCreateBuffer");

        if (buffer) clReleaseMemObject(buffer);
        buffer = next;
        capacity = bytes;
    }
};

}

std::vector<float> GeluOCL(
    const std::vector<float>& input, int platform) {

    if (input.empty()) return {};

    static std::mutex mutex;
    static std::map<int, std::unique_ptr<OpenCLState>> states;
    std::lock_guard<std::mutex> lock(mutex);

    auto& state = states[platform];
    if (!state) {
        auto next = std::make_unique<OpenCLState>();
        next->Initialize(platform);
        state = std::move(next);
    }

    const std::size_t bytes = input.size() * sizeof(float);
    state->EnsureCapacity(bytes);

    Check(clEnqueueWriteBuffer(
              state->queue, state->buffer, CL_TRUE,
              0, bytes, input.data(), 0, nullptr, nullptr),
          "clEnqueueWriteBuffer");

    const cl_ulong n = static_cast<cl_ulong>(input.size());

    Check(clSetKernelArg(state->kernel, 0,
                         sizeof(cl_mem), &state->buffer),
          "clSetKernelArg");
    Check(clSetKernelArg(state->kernel, 1, sizeof(n), &n),
          "clSetKernelArg");

    const std::size_t global = input.size();

    Check(clEnqueueNDRangeKernel(
              state->queue, state->kernel, 1,
              nullptr, &global, nullptr,
              0, nullptr, nullptr),
          "clEnqueueNDRangeKernel");

    std::vector<float> output(input.size());

    Check(clEnqueueReadBuffer(
              state->queue, state->buffer, CL_TRUE,
              0, bytes, output.data(), 0, nullptr, nullptr),
          "clEnqueueReadBuffer");

    return output;
}
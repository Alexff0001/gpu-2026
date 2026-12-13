#define CL_TARGET_OPENCL_VERSION 120
#include "gelu_ocl.h"
#include <CL/cl.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

const char *kSource = R"CLC(
__kernel void gelu(__global const float* input, __global float* output, ulong size) {
    const size_t i = get_global_id(0);
    if (i < size) {
        const float x = input[i];
        output[i] = x / (1.0f + exp(-1.5957691216f * x * (1.0f + 0.044715f * x * x)));
    }
}
)CLC";

void CheckCL(cl_int status) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error("OpenCL error: " + std::to_string(status));
    }
}

struct State {
    int platform_index = -1;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem input = nullptr;
    cl_mem output = nullptr;
    std::size_t capacity = 0;

    ~State() {
        if (input)
            clReleaseMemObject(input);
        if (output)
            clReleaseMemObject(output);
        if (kernel)
            clReleaseKernel(kernel);
        if (program)
            clReleaseProgram(program);
        if (queue)
            clReleaseCommandQueue(queue);
        if (context)
            clReleaseContext(context);
    }

    void Init(int platform) {
        cl_uint count = 0;
        CheckCL(clGetPlatformIDs(0, nullptr, &count));
        if (platform < 0 || static_cast<cl_uint>(platform) >= count) {
            throw std::invalid_argument("Invalid OpenCL platform index");
        }
        std::vector<cl_platform_id> platforms(count);
        CheckCL(clGetPlatformIDs(count, platforms.data(), nullptr));
        cl_device_id device = nullptr;
        // Choose device 0 among GPUs on the requested platform.
        CheckCL(clGetDeviceIDs(platforms[platform], CL_DEVICE_TYPE_GPU, 1, &device, nullptr));
        cl_int status;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
        CheckCL(status);
        queue = clCreateCommandQueue(context, device, 0, &status);
        CheckCL(status);
        program = clCreateProgramWithSource(context, 1, &kSource, nullptr, &status);
        CheckCL(status);
        status = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            std::size_t length = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length);
            std::string log(length, '\0');
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, length, log.data(),
                                  nullptr);
            throw std::runtime_error("OpenCL build failed: " + log);
        }
        kernel = clCreateKernel(program, "gelu", &status);
        CheckCL(status);
        platform_index = platform;
    }

    void Reserve(std::size_t count) {
        if (count <= capacity)
            return;
        // Release the old pair before growing; leave a valid state on errors.
        if (input)
            clReleaseMemObject(input);
        if (output)
            clReleaseMemObject(output);
        input = output = nullptr;
        capacity = 0;
        cl_int status;
        input = clCreateBuffer(context, CL_MEM_READ_ONLY, count * sizeof(float), nullptr, &status);
        CheckCL(status);
        output =
            clCreateBuffer(context, CL_MEM_WRITE_ONLY, count * sizeof(float), nullptr, &status);
        CheckCL(status);
        capacity = count;
    }
};

} // namespace

std::vector<float> GeluOCL(const std::vector<float> &input, int platform) {
    if (input.empty())
        return {};
    // Compile the kernel and create the queue only once per selected platform.
    static thread_local std::unique_ptr<State> state;
    if (!state || state->platform_index != platform) {
        auto next = std::make_unique<State>();
        next->Init(platform);
        state = std::move(next);
    }
    state->Reserve(input.size());
    const std::size_t bytes = input.size() * sizeof(float);
    CheckCL(clEnqueueWriteBuffer(state->queue, state->input, CL_TRUE, 0, bytes, input.data(), 0,
                                 nullptr, nullptr));
    const cl_ulong count = input.size();
    CheckCL(clSetKernelArg(state->kernel, 0, sizeof(cl_mem), &state->input));
    CheckCL(clSetKernelArg(state->kernel, 1, sizeof(cl_mem), &state->output));
    CheckCL(clSetKernelArg(state->kernel, 2, sizeof(count), &count));
    const std::size_t global = input.size();
    CheckCL(clEnqueueNDRangeKernel(state->queue, state->kernel, 1, nullptr, &global, nullptr, 0,
                                   nullptr, nullptr));
    std::vector<float> output(input.size());
    CheckCL(clEnqueueReadBuffer(state->queue, state->output, CL_TRUE, 0, bytes, output.data(), 0,
                                nullptr, nullptr));
    return output;
}

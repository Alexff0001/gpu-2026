#include "gelu_ocl.h"

#include <CL/cl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* const kernel_source = R"CLC(
__kernel void gelu_kernel(__global const float* input,
                          __global float* output,
                          const int size)
{
    const size_t i = get_global_id(0);
    if (i >= (size_t)size)
        return;

    const float x = input[i];
    const float x2 = x * x;
    const float z = 0.7978845608028654f * (x + 0.044715f * x * x2);

    const float a = fabs(z);
    const float e = exp(-2.0f * a);
    const float t = copysign((1.0f - e) / (1.0f + e), z);

    output[i] = 0.5f * x * (1.0f + t);
}
)CLC";

void check_cl(cl_int status, const char* operation)
{
    if (status != CL_SUCCESS)
        throw std::runtime_error(std::string(operation) +
                                 " failed with OpenCL error " +
                                 std::to_string(status));
}

struct OpenCLState {
    cl_context context = nullptr;
    cl_program program = nullptr;
    cl_device_id device = nullptr;
    std::mutex mutex;

    explicit OpenCLState(int platform_index)
    {
        cl_uint platform_count = 0;
        check_cl(clGetPlatformIDs(0, nullptr, &platform_count),
                 "clGetPlatformIDs");

        if (platform_index < 0 ||
            static_cast<cl_uint>(platform_index) >= platform_count)
            throw std::runtime_error("Invalid OpenCL platform index");

        std::vector<cl_platform_id> platforms(platform_count);
        check_cl(clGetPlatformIDs(platform_count, platforms.data(), nullptr),
                 "clGetPlatformIDs");

        cl_uint device_count = 0;
        cl_int status = clGetDeviceIDs(platforms[platform_index],
                                       CL_DEVICE_TYPE_GPU, 0, nullptr,
                                       &device_count);
        if (status == CL_DEVICE_NOT_FOUND || device_count == 0)
            throw std::runtime_error("No GPU device found on selected platform");
        check_cl(status, "clGetDeviceIDs");

        std::vector<cl_device_id> devices(device_count);
        check_cl(clGetDeviceIDs(platforms[platform_index],
                                CL_DEVICE_TYPE_GPU, device_count,
                                devices.data(), nullptr),
                 "clGetDeviceIDs");

        device = devices[0];

        cl_int err = CL_SUCCESS;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        check_cl(err, "clCreateContext");

        const size_t source_length = std::char_traits<char>::length(kernel_source);
        program = clCreateProgramWithSource(context, 1, &kernel_source,
                                            &source_length, &err);
        check_cl(err, "clCreateProgramWithSource");

        err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                  0, nullptr, &log_size);
            std::string log(log_size, '\0');
            if (log_size)
                clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                      log_size, &log[0], nullptr);
            throw std::runtime_error("clBuildProgram failed: " + log);
        }
    }

    ~OpenCLState()
    {
        if (program)
            clReleaseProgram(program);
        if (context)
            clReleaseContext(context);
    }

    OpenCLState(const OpenCLState&) = delete;
    OpenCLState& operator=(const OpenCLState&) = delete;
};

OpenCLState& get_state(int platform)
{
    static std::mutex states_mutex;
    static std::vector<std::pair<int, OpenCLState*>> states;

    std::lock_guard<std::mutex> lock(states_mutex);
    for (const auto& entry : states) {
        if (entry.first == platform)
            return *entry.second;
    }

    OpenCLState* state = new OpenCLState(platform);
    states.emplace_back(platform, state);
    return *state;
}

} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform)
{
    if (input.empty())
        return {};

    if (input.size() > static_cast<size_t>(std::numeric_limits<cl_int>::max()))
        throw std::length_error("Input is too large for OpenCL kernel");

    OpenCLState& state = get_state(platform);
    std::lock_guard<std::mutex> lock(state.mutex);

    cl_int err = CL_SUCCESS;
    cl_command_queue queue = clCreateCommandQueue(state.context, state.device,
                                                   0, &err);
    check_cl(err, "clCreateCommandQueue");

    cl_mem input_buffer = nullptr;
    cl_mem output_buffer = nullptr;
    cl_kernel kernel = nullptr;

    try {
        const size_t bytes = input.size() * sizeof(float);
        input_buffer = clCreateBuffer(state.context,
                                      CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      bytes,
                                      const_cast<float*>(input.data()), &err);
        check_cl(err, "clCreateBuffer(input)");

        output_buffer = clCreateBuffer(state.context, CL_MEM_WRITE_ONLY,
                                       bytes, nullptr, &err);
        check_cl(err, "clCreateBuffer(output)");

        kernel = clCreateKernel(state.program, "gelu_kernel", &err);
        check_cl(err, "clCreateKernel");

        const cl_int count = static_cast<cl_int>(input.size());
        check_cl(clSetKernelArg(kernel, 0, sizeof(cl_mem), &input_buffer),
                 "clSetKernelArg(input)");
        check_cl(clSetKernelArg(kernel, 1, sizeof(cl_mem), &output_buffer),
                 "clSetKernelArg(output)");
        check_cl(clSetKernelArg(kernel, 2, sizeof(cl_int), &count),
                 "clSetKernelArg(size)");

        const size_t local_size = 256;
        const size_t global_size =
            ((input.size() + local_size - 1) / local_size) * local_size;

        check_cl(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr,
                                        &global_size, &local_size,
                                        0, nullptr, nullptr),
                 "clEnqueueNDRangeKernel");

        std::vector<float> result(input.size());
        check_cl(clEnqueueReadBuffer(queue, output_buffer, CL_TRUE, 0, bytes,
                                     result.data(), 0, nullptr, nullptr),
                 "clEnqueueReadBuffer");

        clReleaseKernel(kernel);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        return result;
    } catch (...) {
        if (kernel)
            clReleaseKernel(kernel);
        if (output_buffer)
            clReleaseMemObject(output_buffer);
        if (input_buffer)
            clReleaseMemObject(input_buffer);
        clReleaseCommandQueue(queue);
        throw;
    }
}

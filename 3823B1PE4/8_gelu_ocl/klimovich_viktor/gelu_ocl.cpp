#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <stdexcept>
#include <string>

static const char* kernel_source = R"(
__kernel void gelu(__global const float* input, __global float* output, int size) {
    int i = get_global_id(0);
    if (i < size) {
        float x = input[i];
        output[i] = x / (1.0f + exp(x * (-1.5957691216f - 0.07135481f * x * x)));
    }
}
)";

static void Check(cl_int error, const char* call) {
    if (error != CL_SUCCESS) {
        throw std::runtime_error(std::string(call) + " failed: " + std::to_string(error));
    }
}

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const int size = static_cast<int>(input.size());
    std::vector<float> output(size);
    if (size == 0) {
        return output;
    }

    cl_uint platform_count = 0;
    Check(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs");
    if (platform < 0 || static_cast<cl_uint>(platform) >= platform_count) {
        throw std::runtime_error("invalid platform index");
    }
    std::vector<cl_platform_id> platforms(platform_count);
    Check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs");

    cl_device_id device = nullptr;
    Check(clGetDeviceIDs(platforms[platform], CL_DEVICE_TYPE_GPU, 1, &device, nullptr), "clGetDeviceIDs");

    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem input_buffer = nullptr;
    cl_mem output_buffer = nullptr;

    try {
        cl_int error = CL_SUCCESS;
        const size_t bytes = size * sizeof(float);

        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
        Check(error, "clCreateContext");
        queue = clCreateCommandQueue(context, device, 0, &error);
        Check(error, "clCreateCommandQueue");

        program = clCreateProgramWithSource(context, 1, &kernel_source, nullptr, &error);
        Check(error, "clCreateProgramWithSource");
        Check(clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr), "clBuildProgram");
        kernel = clCreateKernel(program, "gelu", &error);
        Check(error, "clCreateKernel");

        input_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes,
                                      const_cast<float*>(input.data()), &error);
        Check(error, "clCreateBuffer");
        output_buffer = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &error);
        Check(error, "clCreateBuffer");

        Check(clSetKernelArg(kernel, 0, sizeof(cl_mem), &input_buffer), "clSetKernelArg");
        Check(clSetKernelArg(kernel, 1, sizeof(cl_mem), &output_buffer), "clSetKernelArg");
        Check(clSetKernelArg(kernel, 2, sizeof(int), &size), "clSetKernelArg");

        const size_t local_size = 256;
        const size_t global_size = (size + local_size - 1) / local_size * local_size;
        Check(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global_size, &local_size, 0, nullptr, nullptr),
              "clEnqueueNDRangeKernel");
        Check(clEnqueueReadBuffer(queue, output_buffer, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr),
              "clEnqueueReadBuffer");
    } catch (...) {
        if (output_buffer) clReleaseMemObject(output_buffer);
        if (input_buffer) clReleaseMemObject(input_buffer);
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
        throw;
    }

    clReleaseMemObject(output_buffer);
    clReleaseMemObject(input_buffer);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    return output;
}

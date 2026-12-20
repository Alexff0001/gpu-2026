#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <iostream>
#include <string>
#include <vector>
#include <cmath>

const char* kernel_source = R"(
__kernel void gelu_kernel(__global const float* input, __global float* output, const int n) {
    int idx = get_global_id(0);
    if (idx < n) {
        float x = input[idx];
        float x3 = x * x * x;
        float inner = 0.79788456f * (x + 0.044715f * x3);
        float e2 = exp(2.0f * inner);
        float tanh_val = (e2 - 1.0f) / (e2 + 1.0f);
        output[idx] = 0.5f * x * (1.0f + tanh_val);
    }
}
)";

std::vector<float> GeluOCL(const std::vector<float>& input, int platform_idx) {
    const int n = input.size();
    std::vector<float> output(n);
    if (n == 0) return output;

    cl_int err;
    cl_platform_id platform;
    cl_uint num_platforms;

    err = clGetPlatformIDs(platform_idx + 1, nullptr, &num_platforms);
    if (err != CL_SUCCESS || num_platforms <= platform_idx) {
        err = clGetPlatformIDs(1, &platform, nullptr);
        if (err != CL_SUCCESS) return output;
    } else {
        cl_platform_id* platforms = new cl_platform_id[platform_idx + 1];
        clGetPlatformIDs(platform_idx + 1, platforms, nullptr);
        platform = platforms[platform_idx];
        delete[] platforms;
    }

    cl_device_id device;
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
    if (err != CL_SUCCESS) return output;

    cl_context context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);

    size_t bytes = n * sizeof(float);
    cl_mem d_input = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, (void*)input.data(), &err);
    cl_mem d_output = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &err);

    cl_program program = clCreateProgramWithSource(context, 1, &kernel_source, nullptr, &err);
    err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::string log(log_size, ' ');
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, &log[0], nullptr);
        std::cerr << "OpenCL Build Error:\n" << log << std::endl;
        return output;
    }

    cl_kernel kernel = clCreateKernel(program, "gelu_kernel", &err);
    clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_input);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_output);
    clSetKernelArg(kernel, 2, sizeof(int), &n);

    size_t global_work_size = ((n + 255) / 256) * 256;
    size_t local_work_size = 256;
    err = clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global_work_size, &local_work_size, 0, nullptr, nullptr);

    clEnqueueReadBuffer(queue, d_output, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr);

    clReleaseMemObject(d_input);
    clReleaseMemObject(d_output);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return output;
}
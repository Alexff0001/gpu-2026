
#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

const char* GELU_KERNEL = R"CLC(
__kernel void gelu_kernel(
    __global const float* input,
    __global float* output,
    const ulong size
) {
    size_t i = get_global_id(0);

    if (i < size) {
        const float coefficient = 0.79788456f;
        const float cubic_coefficient = 0.044715f;

        float x = input[i];
        float x3 = x * x * x;

        float z = coefficient * (x + cubic_coefficient * x3);

        output[i] = x / (1.0f + exp(-2.0f * z));
    }
}
)CLC";

struct OpenCLState {
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_device_id device = nullptr;
    int platform_index = -1;

    explicit OpenCLState(int platform) {
        try {
            cl_uint platform_count = 0;

            cl_int err = clGetPlatformIDs(
                0, nullptr, &platform_count
            );

            if (err != CL_SUCCESS || platform_count == 0) {
                throw std::runtime_error("No OpenCL platforms found");
            }

            if (platform < 0 ||
                static_cast<cl_uint>(platform) >= platform_count) {
                throw std::invalid_argument("Invalid OpenCL platform index");
            }

            std::vector<cl_platform_id> platforms(platform_count);

            err = clGetPlatformIDs(
                platform_count, platforms.data(), nullptr
            );

            if (err != CL_SUCCESS) {
                throw std::runtime_error("Failed to get OpenCL platforms");
            }

            cl_uint device_count = 0;

            err = clGetDeviceIDs(
                platforms[platform],
                CL_DEVICE_TYPE_GPU,
                0,
                nullptr,
                &device_count
            );

            if (err != CL_SUCCESS || device_count == 0) {
                throw std::runtime_error("No GPU devices found");
            }

            std::vector<cl_device_id> devices(device_count);

            err = clGetDeviceIDs(
                platforms[platform],
                CL_DEVICE_TYPE_GPU,
                device_count,
                devices.data(),
                nullptr
            );

            if (err != CL_SUCCESS) {
                throw std::runtime_error("Failed to get GPU devices");
            }

            device = devices[0];

            cl_context_properties properties[] = {
                CL_CONTEXT_PLATFORM,
                reinterpret_cast<cl_context_properties>(
                    platforms[platform]
                ),
                0
            };

            context = clCreateContext(
                properties, 1, &device, nullptr, nullptr, &err
            );

            if (err != CL_SUCCESS) {
                throw std::runtime_error("Failed to create OpenCL context");
            }

            queue = clCreateCommandQueue(
                context, device, 0, &err
            );

            if (err != CL_SUCCESS) {
                throw std::runtime_error("Failed to create command queue");
            }

            const char* source = GELU_KERNEL;
            size_t source_size = std::strlen(source);

            program = clCreateProgramWithSource(
                context, 1, &source, &source_size, &err
            );

            if (err != CL_SUCCESS) {
                throw std::runtime_error("Failed to create OpenCL program");
            }

            err = clBuildProgram(
                program, 1, &device, nullptr, nullptr, nullptr
            );

            if (err != CL_SUCCESS) {
                size_t log_size = 0;

                clGetProgramBuildInfo(
                    program, device, CL_PROGRAM_BUILD_LOG,
                    0, nullptr, &log_size
                );

                std::string log(log_size, '\0');

                if (log_size > 0) {
                    clGetProgramBuildInfo(
                        program, device, CL_PROGRAM_BUILD_LOG,
                        log_size, log.data(), nullptr
                    );
                }

                throw std::runtime_error(
                    "OpenCL build failed: " + log
                );
            }

            platform_index = platform;
        }
        catch (...) {
            if (program) clReleaseProgram(program);
            if (queue) clReleaseCommandQueue(queue);
            if (context) clReleaseContext(context);

            program = nullptr;
            queue = nullptr;
            context = nullptr;

            throw;
        }
    }

    ~OpenCLState() {
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }

    OpenCLState(const OpenCLState&) = delete;
    OpenCLState& operator=(const OpenCLState&) = delete;
};

std::vector<float> GeluOCL(
    const std::vector<float>& input,
    int platform
) {
    if (input.empty()) {
        return {};
    }

    if (input.size() >
        std::numeric_limits<cl_ulong>::max() / sizeof(float)) {
        throw std::length_error("Input vector is too large");
    }

    static std::unique_ptr<OpenCLState> state =
        std::make_unique<OpenCLState>(platform);

    if (state->platform_index != platform) {
        throw std::invalid_argument(
            "OpenCL platform cannot be changed after initialization"
        );
    }

    std::vector<float> output(input.size());

    const size_t bytes = input.size() * sizeof(float);
    const cl_ulong size = static_cast<cl_ulong>(input.size());

    cl_int err = CL_SUCCESS;

    cl_mem input_buffer = clCreateBuffer(
        state->context,
        CL_MEM_READ_ONLY,
        bytes,
        nullptr,
        &err
    );

    if (err != CL_SUCCESS) {
        throw std::runtime_error("Failed to allocate input buffer");
    }

    cl_mem output_buffer = clCreateBuffer(
        state->context,
        CL_MEM_WRITE_ONLY,
        bytes,
        nullptr,
        &err
    );

    if (err != CL_SUCCESS) {
        clReleaseMemObject(input_buffer);
        throw std::runtime_error("Failed to allocate output buffer");
    }

    cl_kernel kernel = nullptr;

    try {
        err = clEnqueueWriteBuffer(
            state->queue,
            input_buffer,
            CL_TRUE,
            0,
            bytes,
            input.data(),
            0,
            nullptr,
            nullptr
        );

        if (err != CL_SUCCESS) {
            throw std::runtime_error("Failed to copy input to GPU");
        }

        kernel = clCreateKernel(
            state->program, "gelu_kernel", &err
        );

        if (err != CL_SUCCESS) {
            throw std::runtime_error("Failed to create OpenCL kernel");
        }

        err = clSetKernelArg(
            kernel, 0, sizeof(cl_mem), &input_buffer
        );

        err |= clSetKernelArg(
            kernel, 1, sizeof(cl_mem), &output_buffer
        );

        err |= clSetKernelArg(
            kernel, 2, sizeof(cl_ulong), &size
        );

        if (err != CL_SUCCESS) {
            throw std::runtime_error("Failed to set kernel arguments");
        }

        const size_t local_size = 256;
        const size_t global_size =
            ((input.size() + local_size - 1) / local_size) * local_size;

        err = clEnqueueNDRangeKernel(
            state->queue,
            kernel,
            1,
            nullptr,
            &global_size,
            &local_size,
            0,
            nullptr,
            nullptr
        );

        if (err != CL_SUCCESS) {
            throw std::runtime_error("Failed to execute OpenCL kernel");
        }

        err = clEnqueueReadBuffer(
            state->queue,
            output_buffer,
            CL_TRUE,
            0,
            bytes,
            output.data(),
            0,
            nullptr,
            nullptr
        );

        if (err != CL_SUCCESS) {
            throw std::runtime_error("Failed to copy result from GPU");
        }
    }
    catch (...) {
        if (kernel) clReleaseKernel(kernel);
        clReleaseMemObject(output_buffer);
        clReleaseMemObject(input_buffer);
        throw;
    }

    clReleaseKernel(kernel);
    clReleaseMemObject(output_buffer);
    clReleaseMemObject(input_buffer);

    return output;
}

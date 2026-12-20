#include "gelu_ocl.h"

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif

#include <CL/cl.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <memory>
#include <map>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif

static const char* KERNEL_SOURCE = R"CLC(

__kernel void GeluKernel(
    __global float* data,
    ulong n
) {
    size_t i = get_global_id(0);

    if (i < n) {

        float x = data[i];

        float p = 0.7978845608f *
            (x + 0.044715f * x * x * x);

        data[i] = x / (1.0f + native_exp(-2.0f * p));
    }
}

)CLC";

static void checkCL(cl_int error) {

    if (error != CL_SUCCESS) {

        throw std::runtime_error(
            "OpenCL error: " +
            std::to_string(error)
        );
    }
}

// Cache OpenCL objects between calls
class OpenCLContext {

public:

    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;

    explicit OpenCLContext(int platform) {

        cl_int error;

        try {

            cl_uint platform_count = 0;

            checkCL(clGetPlatformIDs(
                0, nullptr, &platform_count
            ));

            if (platform < 0 ||
                static_cast<cl_uint>(platform)
                    >= platform_count) {

                throw std::runtime_error(
                    "Invalid OpenCL platform"
                );
            }

            std::vector<cl_platform_id>
                platforms(platform_count);

            checkCL(clGetPlatformIDs(
                platform_count,
                platforms.data(),
                nullptr
            ));

            cl_platform_id selected =
                platforms[platform];

            // Select GPU device 0
            cl_device_id device;

            checkCL(clGetDeviceIDs(
                selected,
                CL_DEVICE_TYPE_GPU,
                1,
                &device,
                nullptr
            ));

            cl_context_properties properties[] = {
                CL_CONTEXT_PLATFORM,
                reinterpret_cast<cl_context_properties>(
                    selected
                ),
                0
            };

            context = clCreateContext(
                properties,
                1,
                &device,
                nullptr,
                nullptr,
                &error
            );

            checkCL(error);

            queue = clCreateCommandQueue(
                context,
                device,
                0,
                &error
            );

            checkCL(error);

            program = clCreateProgramWithSource(
                context,
                1,
                &KERNEL_SOURCE,
                nullptr,
                &error
            );

            checkCL(error);

            error = clBuildProgram(
                program,
                1,
                &device,
                "-cl-std=CL1.2",
                nullptr,
                nullptr
            );

            if (error != CL_SUCCESS) {

                std::size_t log_size = 0;

                clGetProgramBuildInfo(
                    program,
                    device,
                    CL_PROGRAM_BUILD_LOG,
                    0,
                    nullptr,
                    &log_size
                );

                std::string log(log_size, '\0');

                clGetProgramBuildInfo(
                    program,
                    device,
                    CL_PROGRAM_BUILD_LOG,
                    log_size,
                    log.data(),
                    nullptr
                );

                throw std::runtime_error(
                    "Build failed:\n" + log
                );
            }

            kernel = clCreateKernel(
                program,
                "GeluKernel",
                &error
            );

            checkCL(error);
        }

        catch (...) {

            release();
            throw;
        }
    }

    OpenCLContext(const OpenCLContext&) = delete;

    OpenCLContext& operator=(
        const OpenCLContext&
    ) = delete;

    ~OpenCLContext() {
        release();
    }

private:

    void release() {

        if (kernel)
            clReleaseKernel(kernel);

        if (program)
            clReleaseProgram(program);

        if (queue)
            clReleaseCommandQueue(queue);

        if (context)
            clReleaseContext(context);
    }
};

static OpenCLContext& getContext(int platform) {

    static thread_local std::map<
        int,
        std::unique_ptr<OpenCLContext>
    > contexts;

    auto& context = contexts[platform];

    if (!context) {

        context = std::make_unique<
            OpenCLContext
        >(platform);
    }

    return *context;
}

std::vector<float> GeluOCL(
    const std::vector<float>& input,
    int platform
) {
    if (input.empty()) {
        return {};
    }

    auto& ctx = getContext(platform);

    const cl_ulong n = input.size();

    const std::size_t bytes =
        input.size() * sizeof(float);

    cl_int error;

    cl_mem buffer = clCreateBuffer(
        ctx.context,
        CL_MEM_READ_WRITE,
        bytes,
        nullptr,
        &error
    );

    checkCL(error);

    std::vector<float> result;

    try {

        // Copy input to GPU
        checkCL(clEnqueueWriteBuffer(
            ctx.queue,
            buffer,
            CL_FALSE,
            0,
            bytes,
            input.data(),
            0,
            nullptr,
            nullptr
        ));

        checkCL(clSetKernelArg(
            ctx.kernel,
            0,
            sizeof(cl_mem),
            &buffer
        ));

        checkCL(clSetKernelArg(
            ctx.kernel,
            1,
            sizeof(cl_ulong),
            &n
        ));

        const std::size_t local = BLOCK_SIZE;

        const std::size_t global =
            ((input.size() + local - 1) / local)
            * local;

        // Launch kernel
        checkCL(clEnqueueNDRangeKernel(
            ctx.queue,
            ctx.kernel,
            1,
            nullptr,
            &global,
            &local,
            0,
            nullptr,
            nullptr
        ));

        checkCL(clFlush(ctx.queue));

        // Allocate CPU memory while GPU executes
        result.resize(input.size());

        // Copy results back to CPU
        checkCL(clEnqueueReadBuffer(
            ctx.queue,
            buffer,
            CL_TRUE,
            0,
            bytes,
            result.data(),
            0,
            nullptr,
            nullptr
        ));
    }

    catch (...) {

        clFinish(ctx.queue);
        clReleaseMemObject(buffer);
        throw;
    }

    clReleaseMemObject(buffer);

    return result;
}

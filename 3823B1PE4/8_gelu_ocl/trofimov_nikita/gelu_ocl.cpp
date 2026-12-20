
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include "gelu_ocl.h"

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t LOCAL_SIZE = 128;

const char* KERNEL_SOURCE = R"CLC(
__kernel void gelu_kernel(
    __global const float* input,
    __global float* output,
    const ulong n)
{
    const size_t i = get_global_id(0);

    if (i < n) {
        const float x = input[i];
        const float x2 = x * x;

        const float exponent =
            -x * (1.5957691216057308f +
                  0.0713548162726009f * x2);

        output[i] = x / (1.0f + exp(exponent));
    }
}
)CLC";

void CheckCL(cl_int error, const char* operation)
{
    if (error != CL_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) +
            " failed with OpenCL error " +
            std::to_string(error));
    }
}

class OpenCLContext {
public:
    OpenCLContext() = default;

    ~OpenCLContext()
    {
        Release();
    }

    OpenCLContext(const OpenCLContext&) = delete;
    OpenCLContext& operator=(const OpenCLContext&) = delete;

    void Init(int platform_index)
    {
        if (context_ != nullptr && platform_index_ == platform_index) {
            return;
        }

        Release();

        try {
            cl_uint platform_count = 0;
            CheckCL(
                clGetPlatformIDs(0, nullptr, &platform_count),
                "clGetPlatformIDs");

            if (platform_count == 0) {
                throw std::runtime_error("No OpenCL platforms found");
            }

            if (platform_index < 0 ||
                static_cast<cl_uint>(platform_index) >= platform_count) {
                throw std::runtime_error("Invalid OpenCL platform index");
            }

            std::vector<cl_platform_id> platforms(platform_count);

            CheckCL(
                clGetPlatformIDs(
                    platform_count,
                    platforms.data(),
                    nullptr),
                "clGetPlatformIDs");

            const cl_platform_id platform = platforms[platform_index];

            cl_uint device_count = 0;
            const cl_int device_status = clGetDeviceIDs(
                platform,
                CL_DEVICE_TYPE_GPU,
                0,
                nullptr,
                &device_count);

            if (device_status == CL_DEVICE_NOT_FOUND || device_count == 0) {
                throw std::runtime_error(
                    "No OpenCL GPU found on selected platform");
            }

            CheckCL(device_status, "clGetDeviceIDs");

            std::vector<cl_device_id> devices(device_count);

            CheckCL(
                clGetDeviceIDs(
                    platform,
                    CL_DEVICE_TYPE_GPU,
                    device_count,
                    devices.data(),
                    nullptr),
                "clGetDeviceIDs");

            device_ = devices[0];

            cl_int error = CL_SUCCESS;

            context_ = clCreateContext(
                nullptr,
                1,
                &device_,
                nullptr,
                nullptr,
                &error);

            CheckCL(error, "clCreateContext");

            queue_ = clCreateCommandQueue(
                context_,
                device_,
                0,
                &error);

            CheckCL(error, "clCreateCommandQueue");

            const size_t source_length = std::string(KERNEL_SOURCE).size();

            program_ = clCreateProgramWithSource(
                context_,
                1,
                &KERNEL_SOURCE,
                &source_length,
                &error);

            CheckCL(error, "clCreateProgramWithSource");

            error = clBuildProgram(
                program_,
                1,
                &device_,
                nullptr,
                nullptr,
                nullptr);

            if (error != CL_SUCCESS) {
                size_t log_size = 0;

                clGetProgramBuildInfo(
                    program_,
                    device_,
                    CL_PROGRAM_BUILD_LOG,
                    0,
                    nullptr,
                    &log_size);

                std::string build_log(log_size, '\0');

                if (log_size > 0) {
                    clGetProgramBuildInfo(
                        program_,
                        device_,
                        CL_PROGRAM_BUILD_LOG,
                        log_size,
                        &build_log[0],
                        nullptr);
                }

                throw std::runtime_error(
                    "OpenCL kernel build failed: " + build_log);
            }

            kernel_ = clCreateKernel(
                program_,
                "gelu_kernel",
                &error);

            CheckCL(error, "clCreateKernel");

            platform_index_ = platform_index;
        }
        catch (...) {
            Release();
            throw;
        }
    }

    void Reserve(size_t count)
    {
        if (count <= capacity_) {
            return;
        }

        const size_t bytes = count * sizeof(float);

        cl_int error = CL_SUCCESS;

        cl_mem new_input = clCreateBuffer(
            context_,
            CL_MEM_READ_ONLY,
            bytes,
            nullptr,
            &error);

        CheckCL(error, "clCreateBuffer(input)");

        cl_mem new_output = clCreateBuffer(
            context_,
            CL_MEM_WRITE_ONLY,
            bytes,
            nullptr,
            &error);

        if (error != CL_SUCCESS) {
            clReleaseMemObject(new_input);
            CheckCL(error, "clCreateBuffer(output)");
        }

        if (input_buffer_ != nullptr) {
            clReleaseMemObject(input_buffer_);
        }

        if (output_buffer_ != nullptr) {
            clReleaseMemObject(output_buffer_);
        }

        input_buffer_ = new_input;
        output_buffer_ = new_output;
        capacity_ = count;
    }

    std::vector<float> Compute(const std::vector<float>& input)
    {
        const size_t count = input.size();
        const size_t bytes = count * sizeof(float);

        Reserve(count);

        std::vector<float> output(count);

        CheckCL(
            clEnqueueWriteBuffer(
                queue_,
                input_buffer_,
                CL_TRUE,
                0,
                bytes,
                input.data(),
                0,
                nullptr,
                nullptr),
            "clEnqueueWriteBuffer");

        const cl_ulong n = static_cast<cl_ulong>(count);

        CheckCL(
            clSetKernelArg(
                kernel_,
                0,
                sizeof(cl_mem),
                &input_buffer_),
            "clSetKernelArg(input)");

        CheckCL(
            clSetKernelArg(
                kernel_,
                1,
                sizeof(cl_mem),
                &output_buffer_),
            "clSetKernelArg(output)");

        CheckCL(
            clSetKernelArg(
                kernel_,
                2,
                sizeof(cl_ulong),
                &n),
            "clSetKernelArg(n)");

        const size_t global_size =
            ((count + LOCAL_SIZE - 1) / LOCAL_SIZE) * LOCAL_SIZE;

        CheckCL(
            clEnqueueNDRangeKernel(
                queue_,
                kernel_,
                1,
                nullptr,
                &global_size,
                &LOCAL_SIZE,
                0,
                nullptr,
                nullptr),
            "clEnqueueNDRangeKernel");

        CheckCL(
            clEnqueueReadBuffer(
                queue_,
                output_buffer_,
                CL_TRUE,
                0,
                bytes,
                output.data(),
                0,
                nullptr,
                nullptr),
            "clEnqueueReadBuffer");

        return output;
    }

private:
    void Release()
    {
        if (queue_ != nullptr) {
            clFinish(queue_);
        }

        if (input_buffer_ != nullptr) {
            clReleaseMemObject(input_buffer_);
            input_buffer_ = nullptr;
        }

        if (output_buffer_ != nullptr) {
            clReleaseMemObject(output_buffer_);
            output_buffer_ = nullptr;
        }

        if (kernel_ != nullptr) {
            clReleaseKernel(kernel_);
            kernel_ = nullptr;
        }

        if (program_ != nullptr) {
            clReleaseProgram(program_);
            program_ = nullptr;
        }

        if (queue_ != nullptr) {
            clReleaseCommandQueue(queue_);
            queue_ = nullptr;
        }

        if (context_ != nullptr) {
            clReleaseContext(context_);
            context_ = nullptr;
        }

        device_ = nullptr;
        capacity_ = 0;
        platform_index_ = -1;
    }

    cl_device_id device_ = nullptr;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel kernel_ = nullptr;

    cl_mem input_buffer_ = nullptr;
    cl_mem output_buffer_ = nullptr;

    size_t capacity_ = 0;
    int platform_index_ = -1;
};

} // namespace

std::vector<float> GeluOCL(
    const std::vector<float>& input,
    int platform)
{
    if (input.empty()) {
        return {};
    }

    static OpenCLContext context;
    static std::mutex mutex;

    std::lock_guard<std::mutex> lock(mutex);

    context.Init(platform);
    return context.Compute(input);
}

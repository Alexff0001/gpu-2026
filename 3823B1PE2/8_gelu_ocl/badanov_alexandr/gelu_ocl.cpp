#define CL_TARGET_OPENCL_VERSION 120

#include "gelu_ocl.h"

#include <CL/cl.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

    const char* kGeluKernel = R"CLC(

__kernel void gelu_kernel(
    __global float* data,
    const ulong count)
{
    const size_t index = get_global_id(0);
    const size_t base = index * 4;

    const float k = 0.7978845608028654f;
    const float c = 0.044715f;

    if (base + 3 < count)
    {
        const float4 x = vload4(0, data + base);

        const float4 x3 = x * x * x;
        const float4 z = k * (x + c * x3);

        const float4 result = x / (1.0f + exp(-2.0f * z));

        vstore4(result, 0, data + base);
    }
    else
    {
        for (size_t i = base; i < count; ++i)
        {
            const float x = data[i];
            const float z = k * (x + c * x * x * x);

            data[i] = x / (1.0f + exp(-2.0f * z));
        }
    }
}

)CLC";


    void CheckCL(cl_int status, const char* operation)
    {
        if (status != CL_SUCCESS)
        {
            throw std::runtime_error(
                std::string(operation) +
                " failed, OpenCL error " +
                std::to_string(status)
            );
        }
    }


    class OpenCLGelu
    {
    public:

        OpenCLGelu() = default;

        OpenCLGelu(const OpenCLGelu&) = delete;
        OpenCLGelu& operator=(const OpenCLGelu&) = delete;

        ~OpenCLGelu()
        {
            Release();
        }


        void EnsureInitialized(int platformIndex)
        {
            if (initialized_ && platformIndex == platformIndex_)
            {
                return;
            }

            Release();

            try
            {
                Initialize(platformIndex);
            }
            catch (...)
            {
                Release();
                throw;
            }
        }


        void EnsureBuffer(std::size_t requiredBytes)
        {
            if (buffer_ != nullptr && bufferCapacity_ >= requiredBytes)
            {
                return;
            }

            cl_int status = CL_SUCCESS;

            cl_mem newBuffer = clCreateBuffer(
                context_,
                CL_MEM_READ_WRITE,
                requiredBytes,
                nullptr,
                &status
            );

            CheckCL(status, "clCreateBuffer");

            if (buffer_ != nullptr)
            {
                clReleaseMemObject(buffer_);
            }

            buffer_ = newBuffer;
            bufferCapacity_ = requiredBytes;
        }


        std::vector<float> Execute(const std::vector<float>& input)
        {
            if (input.empty())
            {
                return {};
            }

            if (input.size() >
                std::numeric_limits<std::size_t>::max() / sizeof(float))
            {
                throw std::length_error("Input vector is too large");
            }

            const std::size_t bytes = input.size() * sizeof(float);

            EnsureBuffer(bytes);

            CheckCL(
                clEnqueueWriteBuffer(
                    queue_,
                    buffer_,
                    CL_TRUE,
                    0,
                    bytes,
                    input.data(),
                    0,
                    nullptr,
                    nullptr
                ),
                "clEnqueueWriteBuffer"
            );

            const cl_ulong count = static_cast<cl_ulong>(input.size());

            CheckCL(
                clSetKernelArg(
                    kernel_,
                    0,
                    sizeof(buffer_),
                    &buffer_
                ),
                "clSetKernelArg(0)"
            );

            CheckCL(
                clSetKernelArg(
                    kernel_,
                    1,
                    sizeof(count),
                    &count
                ),
                "clSetKernelArg(1)"
            );

            const std::size_t workItems = (input.size() + 3) / 4;

            const std::size_t localSize = 256;

            const std::size_t globalSize =
                ((workItems + localSize - 1) / localSize) * localSize;

            CheckCL(
                clEnqueueNDRangeKernel(
                    queue_,
                    kernel_,
                    1,
                    nullptr,
                    &globalSize,
                    &localSize,
                    0,
                    nullptr,
                    nullptr
                ),
                "clEnqueueNDRangeKernel"
            );

            std::vector<float> output(input.size());

            CheckCL(
                clEnqueueReadBuffer(
                    queue_,
                    buffer_,
                    CL_TRUE,
                    0,
                    bytes,
                    output.data(),
                    0,
                    nullptr,
                    nullptr
                ),
                "clEnqueueReadBuffer"
            );

            return output;
        }


    private:

        cl_context context_ = nullptr;
        cl_command_queue queue_ = nullptr;
        cl_program program_ = nullptr;
        cl_kernel kernel_ = nullptr;
        cl_mem buffer_ = nullptr;

        std::size_t bufferCapacity_ = 0;

        int platformIndex_ = -1;
        bool initialized_ = false;


        void Initialize(int platformIndex)
        {
            cl_uint platformCount = 0;

            CheckCL(
                clGetPlatformIDs(0, nullptr, &platformCount),
                "clGetPlatformIDs(count)"
            );

            if (platformIndex < 0 ||
                static_cast<cl_uint>(platformIndex) >= platformCount)
            {
                throw std::out_of_range(
                    "OpenCL platform index is out of range"
                );
            }

            std::vector<cl_platform_id> platforms(platformCount);

            CheckCL(
                clGetPlatformIDs(
                    platformCount,
                    platforms.data(),
                    nullptr
                ),
                "clGetPlatformIDs"
            );

            const cl_platform_id platform = platforms[platformIndex];

            cl_uint deviceCount = 0;

            cl_int status = clGetDeviceIDs(
                platform,
                CL_DEVICE_TYPE_GPU,
                0,
                nullptr,
                &deviceCount
            );

            if (status == CL_DEVICE_NOT_FOUND || deviceCount == 0)
            {
                throw std::runtime_error(
                    "Selected OpenCL platform has no GPU device"
                );
            }

            CheckCL(status, "clGetDeviceIDs(count)");

            std::vector<cl_device_id> devices(deviceCount);

            CheckCL(
                clGetDeviceIDs(
                    platform,
                    CL_DEVICE_TYPE_GPU,
                    deviceCount,
                    devices.data(),
                    nullptr
                ),
                "clGetDeviceIDs"
            );

            const cl_device_id device = devices[0];

            context_ = clCreateContext(
                nullptr,
                1,
                &device,
                nullptr,
                nullptr,
                &status
            );

            CheckCL(status, "clCreateContext");

            queue_ = clCreateCommandQueue(
                context_,
                device,
                0,
                &status
            );

            CheckCL(status, "clCreateCommandQueue");

            program_ = clCreateProgramWithSource(
                context_,
                1,
                &kGeluKernel,
                nullptr,
                &status
            );

            CheckCL(status, "clCreateProgramWithSource");

            status = clBuildProgram(
                program_,
                1,
                &device,
                "",
                nullptr,
                nullptr
            );

            if (status != CL_SUCCESS)
            {
                std::size_t logSize = 0;

                clGetProgramBuildInfo(
                    program_,
                    device,
                    CL_PROGRAM_BUILD_LOG,
                    0,
                    nullptr,
                    &logSize
                );

                std::string buildLog(logSize, '\0');

                if (logSize > 0)
                {
                    clGetProgramBuildInfo(
                        program_,
                        device,
                        CL_PROGRAM_BUILD_LOG,
                        logSize,
                        &buildLog[0],
                        nullptr
                    );
                }

                throw std::runtime_error(
                    "OpenCL build failed: " + buildLog
                );
            }

            kernel_ = clCreateKernel(
                program_,
                "gelu_kernel",
                &status
            );

            CheckCL(status, "clCreateKernel");

            platformIndex_ = platformIndex;
            initialized_ = true;
        }


        void Release()
        {
            if (buffer_ != nullptr)
            {
                clReleaseMemObject(buffer_);
                buffer_ = nullptr;
            }

            if (kernel_ != nullptr)
            {
                clReleaseKernel(kernel_);
                kernel_ = nullptr;
            }

            if (program_ != nullptr)
            {
                clReleaseProgram(program_);
                program_ = nullptr;
            }

            if (queue_ != nullptr)
            {
                clReleaseCommandQueue(queue_);
                queue_ = nullptr;
            }

            if (context_ != nullptr)
            {
                clReleaseContext(context_);
                context_ = nullptr;
            }

            bufferCapacity_ = 0;
            platformIndex_ = -1;
            initialized_ = false;
        }
    };


} // namespace


std::vector<float> GeluOCL(
    const std::vector<float>& input,
    int platform)
{
    if (input.empty())
    {
        return {};
    }

    static std::mutex mutex;
    static OpenCLGelu opencl;

    std::lock_guard<std::mutex> lock(mutex);

    opencl.EnsureInitialized(platform);

    return opencl.Execute(input);
}
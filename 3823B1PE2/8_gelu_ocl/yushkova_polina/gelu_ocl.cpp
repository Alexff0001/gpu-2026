#define CL_TARGET_OPENCL_VERSION 120

#include "gelu_ocl.h"

#include <CL/cl.h>

#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char kKernelSource[] = R"CLC(
__kernel void gelu_kernel(__global const float* input,
                          __global float* output,
                          const ulong size)
{
    const ulong index = get_global_id(0) * 4;
    if (index + 3 < size) {
        const float4 value = vload4(0, input + index);
        const float4 argument =
            value * (1.5957691216057308f +
                     0.0713548162726009f * value * value);
        vstore4(value / (1.0f + exp(-argument)), 0, output + index);
        return;
    }
    for (ulong tail = index; tail < size; ++tail) {
        const float value = input[tail];
        const float argument =
            value * (1.5957691216057308f +
                     0.0713548162726009f * value * value);
        output[tail] = value / (1.0f + exp(-argument));
    }
}
)CLC";

void CheckOpenCL(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) +
                                 " failed with OpenCL error " +
                                 std::to_string(status));
    }
}

class OpenCLContext {
public:
    explicit OpenCLContext(int platformIndex) : platformIndex_(platformIndex) {
        try {
            Initialize();
        } catch (...) {
            Release();
            throw;
        }
    }

    ~OpenCLContext() {
        Release();
    }

    OpenCLContext(const OpenCLContext&) = delete;
    OpenCLContext& operator=(const OpenCLContext&) = delete;

    int PlatformIndex() const {
        return platformIndex_;
    }

    void EnsureCapacity(std::size_t elementCount) {
        if (elementCount <= capacity_) {
            return;
        }

        const std::size_t bytes = elementCount * sizeof(float);
        cl_int status = CL_SUCCESS;
        cl_mem newInput = clCreateBuffer(context_, CL_MEM_READ_ONLY, bytes,
                                         nullptr, &status);
        CheckOpenCL(status, "clCreateBuffer input");
        cl_mem newOutput = clCreateBuffer(context_, CL_MEM_WRITE_ONLY, bytes,
                                          nullptr, &status);
        if (status != CL_SUCCESS) {
            clReleaseMemObject(newInput);
            CheckOpenCL(status, "clCreateBuffer output");
        }

        if (input_ != nullptr) clReleaseMemObject(input_);
        if (output_ != nullptr) clReleaseMemObject(output_);
        input_ = newInput;
        output_ = newOutput;
        capacity_ = elementCount;
    }

    std::vector<float> Run(const std::vector<float>& input) {
        EnsureCapacity(input.size());
        const std::size_t bytes = input.size() * sizeof(float);
        CheckOpenCL(clEnqueueWriteBuffer(queue_, input_, CL_FALSE, 0, bytes,
                                         input.data(), 0, nullptr, nullptr),
                    "clEnqueueWriteBuffer");

        const cl_ulong size = static_cast<cl_ulong>(input.size());
        CheckOpenCL(clSetKernelArg(kernel_, 0, sizeof(input_), &input_),
                    "clSetKernelArg(input)");
        CheckOpenCL(clSetKernelArg(kernel_, 1, sizeof(output_), &output_),
                    "clSetKernelArg(output)");
        CheckOpenCL(clSetKernelArg(kernel_, 2, sizeof(size), &size),
                    "clSetKernelArg(size)");

        constexpr std::size_t localSize = 256;
        const std::size_t globalSize =
            (((input.size() + 3) / 4 + localSize - 1) / localSize) *
            localSize;
        CheckOpenCL(clEnqueueNDRangeKernel(queue_, kernel_, 1, nullptr,
                                           &globalSize, &localSize, 0, nullptr,
                                           nullptr),
                    "clEnqueueNDRangeKernel");

        std::vector<float> output(input.size());
        CheckOpenCL(clEnqueueReadBuffer(queue_, output_, CL_TRUE, 0, bytes,
                                        output.data(), 0, nullptr, nullptr),
                    "clEnqueueReadBuffer");
        return output;
    }

private:
    void Initialize() {
        cl_uint platformCount = 0;
        CheckOpenCL(clGetPlatformIDs(0, nullptr, &platformCount),
                    "clGetPlatformIDs(count)");
        if (platformIndex_ < 0 ||
            static_cast<cl_uint>(platformIndex_) >= platformCount) {
            throw std::invalid_argument("OpenCL platform index is out of range");
        }

        std::vector<cl_platform_id> platforms(platformCount);
        CheckOpenCL(clGetPlatformIDs(platformCount, platforms.data(), nullptr),
                    "clGetPlatformIDs");

        cl_uint deviceCount = 0;
        const cl_int deviceQuery = clGetDeviceIDs(
            platforms[platformIndex_], CL_DEVICE_TYPE_GPU, 0, nullptr,
            &deviceCount);
        if (deviceQuery == CL_DEVICE_NOT_FOUND || deviceCount == 0) {
            throw std::runtime_error(
                "The selected OpenCL platform has no GPU device");
        }
        CheckOpenCL(deviceQuery, "clGetDeviceIDs(count)");

        std::vector<cl_device_id> devices(deviceCount);
        CheckOpenCL(clGetDeviceIDs(platforms[platformIndex_],
                                   CL_DEVICE_TYPE_GPU,
                                   deviceCount,
                                   devices.data(),
                                   nullptr),
                    "clGetDeviceIDs");
        device_ = devices[0];

        cl_int status = CL_SUCCESS;
        context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr,
                                   &status);
        CheckOpenCL(status, "clCreateContext");

        queue_ = clCreateCommandQueue(context_, device_, 0, &status);
        CheckOpenCL(status, "clCreateCommandQueue");

        const char* source = kKernelSource;
        program_ = clCreateProgramWithSource(context_, 1, &source,
                                             nullptr, &status);
        CheckOpenCL(status, "clCreateProgramWithSource");

        status = clBuildProgram(program_, 1, &device_, nullptr, nullptr,
                                nullptr);
        if (status != CL_SUCCESS) {
            std::size_t logSize = 0;
            clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG,
                                  0, nullptr, &logSize);
            std::string log(logSize, '\0');
            if (logSize != 0) {
                clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG,
                                      logSize, &log[0], nullptr);
            }
            throw std::runtime_error("clBuildProgram failed: " + log);
        }

        kernel_ = clCreateKernel(program_, "gelu_kernel", &status);
        CheckOpenCL(status, "clCreateKernel");
    }

    void Release() noexcept {
        if (queue_ != nullptr) {
            clFinish(queue_);
        }
        if (input_ != nullptr) clReleaseMemObject(input_);
        if (output_ != nullptr) clReleaseMemObject(output_);
        if (kernel_ != nullptr) clReleaseKernel(kernel_);
        if (program_ != nullptr) clReleaseProgram(program_);
        if (queue_ != nullptr) clReleaseCommandQueue(queue_);
        if (context_ != nullptr) clReleaseContext(context_);
        input_ = nullptr;
        output_ = nullptr;
        kernel_ = nullptr;
        program_ = nullptr;
        queue_ = nullptr;
        context_ = nullptr;
    }

    int platformIndex_;
    cl_device_id device_ = nullptr;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel kernel_ = nullptr;
    cl_mem input_ = nullptr;
    cl_mem output_ = nullptr;
    std::size_t capacity_ = 0;
};

std::mutex g_contextMutex;
std::unique_ptr<OpenCLContext> g_context;

} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }

    std::lock_guard<std::mutex> lock(g_contextMutex);
    if (g_context == nullptr || g_context->PlatformIndex() != platform) {
        g_context = std::make_unique<OpenCLContext>(platform);
    }
    return g_context->Run(input);
}

#include "gelu_ocl.h"

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>

namespace {

constexpr char kGeluSource[] = R"CLC(
__kernel void gelu(__global float* values) {
    const size_t i = get_global_id(0);
    const float x = values[i];
    const float z = 0.7978845608028654f * x * fma(0.044715f * x, x, 1.0f);
    values[i] = 0.5f * x * (1.0f + tanh(z));
}
)CLC";

void CheckOpenCL(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " (OpenCL error " + std::to_string(status) + ")");
    }
}

template <typename Handle, auto Release>
using ClResource = std::unique_ptr<std::remove_pointer_t<Handle>, decltype(Release)>;

struct GeluEnvironment {
    ClResource<cl_context, &clReleaseContext> context{nullptr, &clReleaseContext};
    ClResource<cl_command_queue, &clReleaseCommandQueue> queue{nullptr, &clReleaseCommandQueue};
    ClResource<cl_program, &clReleaseProgram> program{nullptr, &clReleaseProgram};
    ClResource<cl_kernel, &clReleaseKernel> kernel{nullptr, &clReleaseKernel};

    explicit GeluEnvironment(int platform_index) {
        cl_uint platform_count = 0;
        CheckOpenCL(clGetPlatformIDs(0, nullptr, &platform_count), "Count OpenCL platforms");
        if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= platform_count) {
            throw std::out_of_range("OpenCL platform index is out of range");
        }
        std::vector<cl_platform_id> platforms(platform_count);
        CheckOpenCL(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "List OpenCL platforms");

        const auto platform = platforms[platform_index];
        const cl_context_properties properties[] = {
            CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform), 0
        };
        cl_device_id device = nullptr;
        CheckOpenCL(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr), "Select first GPU");

        cl_int status = CL_SUCCESS;
        context.reset(clCreateContext(properties, 1, &device, nullptr, nullptr, &status));
        CheckOpenCL(status, "Create OpenCL context");
        queue.reset(clCreateCommandQueue(context.get(), device, 0, &status));
        CheckOpenCL(status, "Create OpenCL queue");

        const char* source = kGeluSource;
        program.reset(clCreateProgramWithSource(context.get(), 1, &source, nullptr, &status));
        CheckOpenCL(status, "Create OpenCL program");
        status = clBuildProgram(program.get(), 1, &device, nullptr, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            std::size_t length = 0;
            clGetProgramBuildInfo(program.get(), device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length);
            std::string log(length, '\0');
            if (length != 0) {
                clGetProgramBuildInfo(program.get(), device, CL_PROGRAM_BUILD_LOG, length, log.data(), nullptr);
            }
            throw std::runtime_error("Build OpenCL GELU failed: " + log);
        }
        kernel.reset(clCreateKernel(program.get(), "gelu", &status));
        CheckOpenCL(status, "Create OpenCL GELU kernel");
    }
};

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }

    // Kernel arguments are mutable, so each calling thread owns its queue and kernel.
    thread_local std::unordered_map<int, GeluEnvironment> environments;
    auto& environment = environments.try_emplace(platform, platform).first->second;

    const auto count = input.size();
    const auto bytes = count * sizeof(float);
    cl_int status = CL_SUCCESS;
    ClResource<cl_mem, &clReleaseMemObject> device_values(
        clCreateBuffer(environment.context.get(), CL_MEM_READ_WRITE, bytes, nullptr, &status),
        &clReleaseMemObject);
    CheckOpenCL(status, "Allocate OpenCL GELU buffer");

    const auto queue = environment.queue.get();
    const auto kernel = environment.kernel.get();
    const auto buffer = device_values.get();
    CheckOpenCL(clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, bytes, input.data(),
                                    0, nullptr, nullptr), "Copy input to GPU");
    CheckOpenCL(clSetKernelArg(kernel, 0, sizeof(buffer), &buffer), "Set GELU kernel argument");
    CheckOpenCL(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &count, nullptr,
                                      0, nullptr, nullptr), "Launch OpenCL GELU");

    std::vector<float> result(count);
    CheckOpenCL(clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, bytes, result.data(),
                                   0, nullptr, nullptr), "Copy GELU from GPU");
    return result;
}

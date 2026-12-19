#include "gelu_ocl.h"
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
constexpr char program_text[] = R"(
__kernel void activate(__global float *data)
{
    size_t pos = get_global_id(0);
    float x = data[pos];
    float exponent = -1.5957691216f * x * (1.0f + 0.044715f * x * x);
    data[pos] = x / (1.0f + exp(exponent));
}
)";

void verify(cl_int code)
{
    if (code != CL_SUCCESS)
        throw std::runtime_error("OpenCL status " + std::to_string(code));
}

template<class T, class Release>
auto own(T object, Release release, cl_int status)
{
    verify(status);
    return std::unique_ptr<std::remove_pointer_t<T>, Release>(object, release);
}

cl_device_id select_gpu(int index)
{
    cl_uint size = 0;
    verify(clGetPlatformIDs(0, nullptr, &size));
    if (index < 0 || static_cast<cl_uint>(index) >= size)
        throw std::out_of_range("Unknown OpenCL platform");
    std::vector<cl_platform_id> ids(size);
    verify(clGetPlatformIDs(size, ids.data(), nullptr));
    cl_device_id gpu;
    verify(clGetDeviceIDs(ids[index], CL_DEVICE_TYPE_GPU, 1, &gpu, nullptr));
    return gpu;
}
} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform)
{
    if (input.empty()) return {};
    const auto gpu = select_gpu(platform);
    cl_int status;
    auto ctx = clCreateContext(nullptr, 1, &gpu, nullptr, nullptr, &status);
    auto context = own(ctx, clReleaseContext, status);
    auto q = clCreateCommandQueue(ctx, gpu, 0, &status);
    auto queue = own(q, clReleaseCommandQueue, status);

    const char* text = program_text;
    auto prog = clCreateProgramWithSource(ctx, 1, &text, nullptr, &status);
    auto program = own(prog, clReleaseProgram, status);
    verify(clBuildProgram(prog, 1, &gpu, nullptr, nullptr, nullptr));
    auto fn = clCreateKernel(prog, "activate", &status);
    auto kernel = own(fn, clReleaseKernel, status);

    const size_t count = input.size();
    const size_t bytes = count * sizeof(float);
    auto mem = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes,
                              const_cast<float*>(input.data()), &status);
    auto buffer = own(mem, clReleaseMemObject, status);
    verify(clSetKernelArg(fn, 0, sizeof(mem), &mem));
    verify(clEnqueueNDRangeKernel(q, fn, 1, nullptr, &count, nullptr, 0, nullptr, nullptr));

    std::vector<float> output(count);
    verify(clEnqueueReadBuffer(q, mem, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr));
    return output;
}

#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// GELU(x) = 0.5 x (1 + tanh(u / 2)) = x / (1 + exp(-u)),
// u = 2 * sqrt(2/pi) * (x + 0.044715 x^3) = x * (1.5957691216 + 0.0713548163 x^2).
// Each work-item handles 4 values; the tail (n % 4) is handled by the last item.
constexpr char kGeluSource[] = R"CLC(
inline float4 gelu4(float4 x) {
    const float4 u = x * (1.5957691216f + 0.0713548163f * x * x);
    return x / (1.0f + native_exp(-u));
}

inline float gelu1(float x) {
    const float u = x * (1.5957691216f + 0.0713548163f * x * x);
    return x / (1.0f + native_exp(-u));
}

__kernel void gelu(__global const float* restrict src,
                   __global float* restrict dst,
                   const uint n)
{
    const uint base = (uint)get_global_id(0) * 4u;
    if (base + 3u < n) {
        vstore4(gelu4(vload4(0, src + base)), 0, dst + base);
    } else {
        for (uint i = base; i < n; ++i) {
            dst[i] = gelu1(src[i]);
        }
    }
}
)CLC";

void Check(cl_int status, const char* what) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed, code " + std::to_string(status));
    }
}

// All OpenCL boilerplate is done once per platform and kept between calls.
class GeluRuntime {
public:
    explicit GeluRuntime(int platform_index) : platform_index_(platform_index) {
        cl_uint platform_count = 0;
        Check(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs");
        std::vector<cl_platform_id> platforms(platform_count);
        Check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs");
        if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= platform_count) {
            throw std::runtime_error("wrong OpenCL platform index");
        }

        cl_uint device_count = 0;
        Check(clGetDeviceIDs(platforms[platform_index], CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count),
              "clGetDeviceIDs");
        std::vector<cl_device_id> devices(device_count);
        Check(clGetDeviceIDs(platforms[platform_index], CL_DEVICE_TYPE_GPU, device_count,
                             devices.data(), nullptr),
              "clGetDeviceIDs");
        device_ = devices[0];

        cl_int status = CL_SUCCESS;
        context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &status);
        Check(status, "clCreateContext");
        queue_ = clCreateCommandQueue(context_, device_, 0, &status);
        Check(status, "clCreateCommandQueue");

        const char* source = kGeluSource;
        program_ = clCreateProgramWithSource(context_, 1, &source, nullptr, &status);
        Check(status, "clCreateProgramWithSource");
        status = clBuildProgram(program_, 1, &device_, "-cl-fast-relaxed-math", nullptr, nullptr);
        if (status != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            std::string log(log_size, '\0');
            clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, log_size, &log[0], nullptr);
            throw std::runtime_error("OpenCL build error:\n" + log);
        }
        kernel_ = clCreateKernel(program_, "gelu", &status);
        Check(status, "clCreateKernel");
    }

    ~GeluRuntime() {
        if (src_) clReleaseMemObject(src_);
        if (dst_) clReleaseMemObject(dst_);
        if (kernel_) clReleaseKernel(kernel_);
        if (program_) clReleaseProgram(program_);
        if (queue_) clReleaseCommandQueue(queue_);
        if (context_) clReleaseContext(context_);
    }

    GeluRuntime(const GeluRuntime&) = delete;
    GeluRuntime& operator=(const GeluRuntime&) = delete;

    int PlatformIndex() const { return platform_index_; }

    std::vector<float> Run(const std::vector<float>& input) {
        const std::size_t n = input.size();
        const std::size_t bytes = n * sizeof(float);
        EnsureBuffers(bytes);

        Check(clEnqueueWriteBuffer(queue_, src_, CL_FALSE, 0, bytes, input.data(), 0, nullptr, nullptr),
              "clEnqueueWriteBuffer");

        const cl_uint count = static_cast<cl_uint>(n);
        Check(clSetKernelArg(kernel_, 0, sizeof(cl_mem), &src_), "clSetKernelArg");
        Check(clSetKernelArg(kernel_, 1, sizeof(cl_mem), &dst_), "clSetKernelArg");
        Check(clSetKernelArg(kernel_, 2, sizeof(cl_uint), &count), "clSetKernelArg");

        const std::size_t local = 256;
        const std::size_t items = (n + 3) / 4;
        const std::size_t global = (items + local - 1) / local * local;
        Check(clEnqueueNDRangeKernel(queue_, kernel_, 1, nullptr, &global, &local, 0, nullptr, nullptr),
              "clEnqueueNDRangeKernel");
        Check(clFlush(queue_), "clFlush");  // start the GPU work now

        // Host allocation overlaps with the copy and the kernel.
        std::vector<float> output(n);

        Check(clEnqueueReadBuffer(queue_, dst_, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr),
              "clEnqueueReadBuffer");
        return output;
    }

private:
    void EnsureBuffers(std::size_t bytes) {
        if (bytes <= capacity_) {
            return;
        }
        if (src_) clReleaseMemObject(src_);
        if (dst_) clReleaseMemObject(dst_);
        src_ = nullptr;
        dst_ = nullptr;
        capacity_ = 0;
        cl_int status = CL_SUCCESS;
        src_ = clCreateBuffer(context_, CL_MEM_READ_ONLY, bytes, nullptr, &status);
        Check(status, "clCreateBuffer");
        dst_ = clCreateBuffer(context_, CL_MEM_WRITE_ONLY, bytes, nullptr, &status);
        Check(status, "clCreateBuffer");
        capacity_ = bytes;
    }

    int platform_index_;
    cl_device_id device_ = nullptr;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel kernel_ = nullptr;
    cl_mem src_ = nullptr;
    cl_mem dst_ = nullptr;
    std::size_t capacity_ = 0;
};

GeluRuntime& Runtime(int platform) {
    static thread_local std::unique_ptr<GeluRuntime> runtime;
    if (!runtime || runtime->PlatformIndex() != platform) {
        runtime = std::make_unique<GeluRuntime>(platform);
    }
    return *runtime;
}

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }
    return Runtime(platform).Run(input);
}

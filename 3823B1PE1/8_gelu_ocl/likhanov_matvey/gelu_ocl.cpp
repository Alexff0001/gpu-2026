#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

const char kKernelSource[] = R"OCL(
static inline float gelu_scalar(float x) {
    const float t = 1.5957691216f * x + 0.0713548163f * x * x * x;
    return x / (1.0f + exp(-t));
}

static inline float4 gelu_vector(float4 x) {
    const float4 x2 = x * x;
    const float4 t = 1.5957691216f * x + 0.0713548163f * x * x2;
    return x / (1.0f + exp(-t));
}

__kernel void gelu_kernel(__global const float* restrict src,
                          __global float* restrict dst,
                          const ulong n)
{
    const ulong id = (ulong)get_global_id(0);
    const ulong step = (ulong)get_global_size(0) * 8ul;
    for (ulong base = id * 8ul; base < n; base += step) {
        if (base + 7ul < n) {
            vstore4(gelu_vector(vload4(0, src + base)), 0, dst + base);
            vstore4(gelu_vector(vload4(0, src + base + 4ul)), 0, dst + base + 4ul);
        } else {
            const ulong end = (base + 8ul < n) ? base + 8ul : n;
            for (ulong i = base; i < end; ++i) {
                dst[i] = gelu_scalar(src[i]);
            }
        }
    }
}
)OCL";

void Ensure(cl_int code, const char* stage) {
    if (code == CL_SUCCESS) {
        return;
    }
    throw std::runtime_error(std::string(stage) + " returned OpenCL error " +
                             std::to_string(static_cast<int>(code)));
}

std::string BuildLog(cl_program program, cl_device_id device) {
    std::size_t length = 0;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length);
    if (length == 0) {
        return {};
    }
    std::string log(length, '\0');
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, length, log.data(), nullptr);
    return log;
}

class OclWorker {
public:
    explicit OclWorker(int platform_index) : platform_index_(platform_index) {
        cl_uint platform_total = 0;
        Ensure(clGetPlatformIDs(0, nullptr, &platform_total), "clGetPlatformIDs");
        if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= platform_total) {
            throw std::runtime_error("OpenCL platform index is out of range");
        }
        std::vector<cl_platform_id> platform_ids(platform_total);
        Ensure(clGetPlatformIDs(platform_total, platform_ids.data(), nullptr),
               "clGetPlatformIDs");

        cl_uint gpu_total = 0;
        Ensure(clGetDeviceIDs(platform_ids[platform_index], CL_DEVICE_TYPE_GPU, 0, nullptr,
                              &gpu_total),
               "clGetDeviceIDs");
        if (gpu_total == 0) {
            throw std::runtime_error("No OpenCL GPU device on selected platform");
        }
        std::vector<cl_device_id> gpu_ids(gpu_total);
        Ensure(clGetDeviceIDs(platform_ids[platform_index], CL_DEVICE_TYPE_GPU, gpu_total,
                              gpu_ids.data(), nullptr),
               "clGetDeviceIDs");
        device_ = gpu_ids[0];

        cl_int code = CL_SUCCESS;
        context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &code);
        Ensure(code, "clCreateContext");
        queue_ = clCreateCommandQueue(context_, device_, 0, &code);
        Ensure(code, "clCreateCommandQueue");

        const char* sources[] = {kKernelSource};
        program_ = clCreateProgramWithSource(context_, 1, sources, nullptr, &code);
        Ensure(code, "clCreateProgramWithSource");

        code = clBuildProgram(program_, 1, &device_, nullptr, nullptr, nullptr);
        if (code != CL_SUCCESS) {
            throw std::runtime_error("OpenCL program build failed:\n" + BuildLog(program_, device_));
        }

        kernel_ = clCreateKernel(program_, "gelu_kernel", &code);
        Ensure(code, "clCreateKernel");
    }

    ~OclWorker() {
        if (in_buffer_ != nullptr) clReleaseMemObject(in_buffer_);
        if (out_buffer_ != nullptr) clReleaseMemObject(out_buffer_);
        if (kernel_ != nullptr) clReleaseKernel(kernel_);
        if (program_ != nullptr) clReleaseProgram(program_);
        if (queue_ != nullptr) clReleaseCommandQueue(queue_);
        if (context_ != nullptr) clReleaseContext(context_);
    }

    OclWorker(const OclWorker&) = delete;
    OclWorker& operator=(const OclWorker&) = delete;

    int platform_index() const { return platform_index_; }

    std::vector<float> Process(const std::vector<float>& src) {
        std::lock_guard<std::mutex> lock(call_mutex_);
        const std::size_t count = src.size();
        const std::size_t bytes = count * sizeof(float);
        PrepareBuffers(bytes);

        Ensure(clEnqueueWriteBuffer(queue_, in_buffer_, CL_FALSE, 0, bytes, src.data(), 0,
                                    nullptr, nullptr),
               "clEnqueueWriteBuffer");

        const cl_ulong n = static_cast<cl_ulong>(count);
        Ensure(clSetKernelArg(kernel_, 0, sizeof(cl_mem), &in_buffer_), "clSetKernelArg");
        Ensure(clSetKernelArg(kernel_, 1, sizeof(cl_mem), &out_buffer_), "clSetKernelArg");
        Ensure(clSetKernelArg(kernel_, 2, sizeof(cl_ulong), &n), "clSetKernelArg");

        const std::size_t local_size = 128;
        const std::size_t work_items = (count + 7) / 8;
        const std::size_t global_size =
            ((work_items + local_size - 1) / local_size) * local_size;
        Ensure(clEnqueueNDRangeKernel(queue_, kernel_, 1, nullptr, &global_size, &local_size,
                                      0, nullptr, nullptr),
               "clEnqueueNDRangeKernel");
        Ensure(clFlush(queue_), "clFlush");

        std::vector<float> dst(count);
        Ensure(clEnqueueReadBuffer(queue_, out_buffer_, CL_TRUE, 0, bytes, dst.data(), 0,
                                   nullptr, nullptr),
               "clEnqueueReadBuffer");
        return dst;
    }

private:
    void PrepareBuffers(std::size_t bytes) {
        if (bytes <= capacity_) {
            return;
        }
        if (in_buffer_ != nullptr) clReleaseMemObject(in_buffer_);
        if (out_buffer_ != nullptr) clReleaseMemObject(out_buffer_);
        in_buffer_ = nullptr;
        out_buffer_ = nullptr;
        capacity_ = 0;

        cl_int code = CL_SUCCESS;
        in_buffer_ = clCreateBuffer(context_, CL_MEM_READ_ONLY, bytes, nullptr, &code);
        Ensure(code, "clCreateBuffer(input)");
        out_buffer_ = clCreateBuffer(context_, CL_MEM_WRITE_ONLY, bytes, nullptr, &code);
        Ensure(code, "clCreateBuffer(output)");
        capacity_ = bytes;
    }

    int platform_index_;
    cl_device_id device_ = nullptr;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel kernel_ = nullptr;
    cl_mem in_buffer_ = nullptr;
    cl_mem out_buffer_ = nullptr;
    std::size_t capacity_ = 0;
    std::mutex call_mutex_;
};

OclWorker& GetWorker(int platform) {
    static std::mutex workers_mutex;
    static std::unordered_map<int, std::unique_ptr<OclWorker>> workers;
    std::lock_guard<std::mutex> lock(workers_mutex);
    auto it = workers.find(platform);
    if (it == workers.end()) {
        it = workers.emplace(platform, std::make_unique<OclWorker>(platform)).first;
    }
    return *it->second;
}

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }
    return GetWorker(platform).Process(input);
}

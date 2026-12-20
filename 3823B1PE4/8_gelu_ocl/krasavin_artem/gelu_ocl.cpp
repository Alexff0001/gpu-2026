#include "gelu_ocl.h"

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#ifndef CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#endif
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace {

constexpr char GeluSource[] = R"CLC(
__kernel void gelu(__global float* values) {
    const size_t index = get_global_id(0);
    const float x = values[index];
    const float z = 1.5957691216057308f * (x + 0.044715f * x * x * x);
    const float e = exp(-fabs(z));
    values[index] = (z < 0.0f ? x * e : x) / (1.0f + e);
}
)CLC";

template <typename Handle, cl_int (CL_API_CALL *Release)(Handle)>
struct ClDeleter {
    void operator()(Handle handle) const noexcept {
        Release(handle);
    }
};

template <typename Handle, cl_int (CL_API_CALL *Release)(Handle)>
using ClObject = std::unique_ptr<typename std::remove_pointer<Handle>::type, ClDeleter<Handle, Release>>;

void CheckCl(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed with OpenCL status " +
                                 std::to_string(status));
    }
}

cl_platform_id PlatformAt(int index) {
    if (index < 0) {
        throw std::out_of_range("Invalid OpenCL platform index " + std::to_string(index));
    }

    cl_uint count = 0;
    CheckCl(clGetPlatformIDs(0, nullptr, &count), "clGetPlatformIDs");
    if (static_cast<cl_uint>(index) >= count) {
        throw std::out_of_range("Invalid OpenCL platform index " + std::to_string(index));
    }

    std::vector<cl_platform_id> platforms(count);
    CheckCl(clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");
    return platforms[static_cast<std::size_t>(index)];
}

std::string BuildLog(cl_program program, cl_device_id device) {
    std::size_t length = 0;
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length) != CL_SUCCESS ||
        length == 0) {
        return {};
    }

    std::vector<char> log(length);
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log.size(), log.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    if (log.back() == '\0') {
        log.pop_back();
    }
    return std::string(log.begin(), log.end());
}

class GeluEngine {
public:
    explicit GeluEngine(cl_platform_id platform) {
        cl_device_id device = nullptr;
        CheckCl(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr), "clGetDeviceIDs");

        cl_int status = CL_SUCCESS;
        const cl_context_properties properties[] = {
            CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform), 0
        };
        context_.reset(clCreateContext(properties, 1, &device, nullptr, nullptr, &status));
        CheckCl(status, "clCreateContext");

        const char* source = GeluSource;
        const std::size_t length = sizeof(GeluSource) - 1;
        program_.reset(clCreateProgramWithSource(context_.get(), 1, &source, &length, &status));
        CheckCl(status, "clCreateProgramWithSource");

        status = clBuildProgram(program_.get(), 1, &device, nullptr, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            throw std::runtime_error("clBuildProgram failed with OpenCL status " + std::to_string(status) +
                                     "\n" + BuildLog(program_.get(), device));
        }

        queue_.reset(clCreateCommandQueue(context_.get(), device, 0, &status));
        CheckCl(status, "clCreateCommandQueue");
        kernel_.reset(clCreateKernel(program_.get(), "gelu", &status));
        CheckCl(status, "clCreateKernel");
    }

    std::vector<float> Apply(const std::vector<float>& input) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const std::size_t size = input.size();
        const std::size_t bytes = size * sizeof(float);
        cl_int status = CL_SUCCESS;
        const ClObject<cl_mem, clReleaseMemObject> buffer(
            clCreateBuffer(context_.get(), CL_MEM_READ_WRITE, bytes, nullptr, &status)
        );
        CheckCl(status, "clCreateBuffer");

        const cl_mem memory = buffer.get();
        CheckCl(clSetKernelArg(kernel_.get(), 0, sizeof(memory), &memory), "clSetKernelArg");
        CheckCl(clEnqueueWriteBuffer(queue_.get(), memory, CL_TRUE, 0, bytes, input.data(), 0, nullptr, nullptr),
                "clEnqueueWriteBuffer");
        CheckCl(clEnqueueNDRangeKernel(queue_.get(), kernel_.get(), 1, nullptr, &size, nullptr, 0, nullptr, nullptr),
                "clEnqueueNDRangeKernel");
        CheckCl(clFlush(queue_.get()), "clFlush");

        std::vector<float> output(size);
        CheckCl(clEnqueueReadBuffer(queue_.get(), memory, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr),
                "clEnqueueReadBuffer");
        return output;
    }

private:
    ClObject<cl_context, clReleaseContext> context_;
    ClObject<cl_program, clReleaseProgram> program_;
    ClObject<cl_command_queue, clReleaseCommandQueue> queue_;
    ClObject<cl_kernel, clReleaseKernel> kernel_;
    std::mutex mutex_;
};

GeluEngine& EngineFor(int platform) {
    static std::mutex mutex;
    static std::map<int, std::unique_ptr<GeluEngine>> engines;
    const std::lock_guard<std::mutex> lock(mutex);

    const auto existing = engines.find(platform);
    if (existing != engines.end()) {
        return *existing->second;
    }

    std::unique_ptr<GeluEngine> engine(new GeluEngine(PlatformAt(platform)));
    return *engines.emplace(platform, std::move(engine)).first->second;
}

}

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }

    return EngineFor(platform).Apply(input);
}

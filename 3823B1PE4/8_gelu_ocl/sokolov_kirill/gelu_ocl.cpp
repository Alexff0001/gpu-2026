#include "gelu_ocl.h"

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

constexpr char source[] = R"CLC(
__kernel void gelu(__global float* data, ulong count) {
    const size_t i = get_global_id(0) * 4;
    const float linear = 1.5957691216f;
    const float cubic = linear * 0.044715f;

    if (i + 4 <= count) {
        const float4 x = vload4(0, data + i);
        const float4 z = x * fma((float4)(cubic), x * x, (float4)(linear));
        const float4 e = native_exp(-fabs(z));
        const float4 numerator = select((float4)(1.0f), e, x < 0.0f);
        vstore4(x * native_divide(numerator, 1.0f + e), 0, data + i);
    } else {
        for (size_t j = i; j < count; ++j) {
            const float x = data[j];
            const float z = x * fma(cubic, x * x, linear);
            const float e = native_exp(-fabs(z));
            data[j] = x * native_divide(x < 0.0f ? e : 1.0f, 1.0f + e);
        }
    }
}
)CLC";

void Check(cl_int status) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error("OpenCL error " + std::to_string(status));
    }
}

struct GeluState {
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem buffer = nullptr;
    std::size_t capacity = 0;

    ~GeluState() {
        if (buffer) clReleaseMemObject(buffer);
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }

    void Initialize(int platform) {
        cl_uint count = 0;
        Check(clGetPlatformIDs(0, nullptr, &count));
        if (platform < 0 || static_cast<cl_uint>(platform) >= count) {
            throw std::invalid_argument("Invalid OpenCL platform");
        }
        std::vector<cl_platform_id> platforms(count);
        Check(clGetPlatformIDs(count, platforms.data(), nullptr));

        const cl_platform_id selected = platforms[platform];
        cl_device_id device;
        Check(clGetDeviceIDs(selected, CL_DEVICE_TYPE_GPU, 1, &device, nullptr));
        const cl_context_properties properties[] = {
            CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(selected), 0
        };

        cl_int status;
        context = clCreateContext(properties, 1, &device, nullptr, nullptr, &status);
        Check(status);
        queue = clCreateCommandQueue(context, device, 0, &status);
        Check(status);

        const char* text = source;
        program = clCreateProgramWithSource(context, 1, &text, nullptr, &status);
        Check(status);
        status = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            std::size_t length = 0;
            Check(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length));
            std::string log(length, '\0');
            Check(clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, length, log.data(), nullptr));
            throw std::runtime_error(log.c_str());
        }
        kernel = clCreateKernel(program, "gelu", &status);
        Check(status);
    }

    void Reserve(std::size_t bytes) {
        if (bytes <= capacity) {
            return;
        }
        if (buffer) {
            Check(clReleaseMemObject(buffer));
            buffer = nullptr;
            capacity = 0;
        }

        cl_int status;
        buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &status);
        Check(status);
        capacity = bytes;
    }
};

GeluState& GetState(int platform) {
    thread_local std::unordered_map<int, std::unique_ptr<GeluState>> cache;
    auto& state = cache[platform];
    if (!state) {
        auto initialized = std::make_unique<GeluState>();
        initialized->Initialize(platform);
        state = std::move(initialized);
    }
    return *state;
}

}

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }

    auto& state = GetState(platform);
    const std::size_t bytes = input.size() * sizeof(float);
    const cl_ulong count = input.size();
    state.Reserve(bytes);
    Check(clSetKernelArg(state.kernel, 0, sizeof(state.buffer), &state.buffer));
    Check(clSetKernelArg(state.kernel, 1, sizeof(count), &count));

    const std::size_t work = (input.size() + 3) / 4;
    Check(clEnqueueWriteBuffer(state.queue, state.buffer, CL_TRUE, 0, bytes,
                               input.data(), 0, nullptr, nullptr));
    Check(clEnqueueNDRangeKernel(state.queue, state.kernel, 1, nullptr, &work,
                                 nullptr, 0, nullptr, nullptr));

    std::vector<float> output(input.size());
    Check(clEnqueueReadBuffer(state.queue, state.buffer, CL_TRUE, 0, bytes,
                              output.data(), 0, nullptr, nullptr));
    return output;
}

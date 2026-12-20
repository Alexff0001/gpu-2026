#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include "gelu_ocl.h"

#include <CL/cl.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::size_t kBlockSize = 256;
constexpr std::size_t kElementsPerThread = 4;

const char kKernelSource[] = R"CLC(
__kernel void gelu(__global float* data, const int n) {
    const int tid = get_global_id(0);
    const int index = tid * 4;

    const float kScale = 1.5957691216057308f;
    const float kCubic = 0.044715f * kScale;

    if (index + 4 <= n) {
        const float4 value = vload4(tid, data);

        const float4 scaled =
            value * (kScale + kCubic * value * value);

        const float4 result = value / (1.0f + exp(-scaled));

        vstore4(result, tid, data);
    } else {
        for (int i = index; i < n; ++i) {
            const float value = data[i];
            const float scaled =
                value * (kScale + kCubic * value * value);

            data[i] = value / (1.0f + exp(-scaled));
        }
    }
}
)CLC";

void check_opencl_error(cl_int status) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error("OpenCL error");
    }
}

struct OpenCLRuntime {
    int current_platform = -1;

    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem buffer = nullptr;

    std::size_t buffer_capacity = 0;

    OpenCLRuntime() = default;

    ~OpenCLRuntime() {
        release();
    }

    OpenCLRuntime(const OpenCLRuntime&) = delete;
    OpenCLRuntime& operator=(const OpenCLRuntime&) = delete;

    OpenCLRuntime(OpenCLRuntime&&) = delete;
    OpenCLRuntime& operator=(OpenCLRuntime&&) = delete;

    void release() {
        if (queue != nullptr) {
            clFinish(queue);
        }

        if (buffer != nullptr) {
            clReleaseMemObject(buffer);
            buffer = nullptr;
        }

        buffer_capacity = 0;

        if (kernel != nullptr) {
            clReleaseKernel(kernel);
            kernel = nullptr;
        }

        if (program != nullptr) {
            clReleaseProgram(program);
            program = nullptr;
        }

        if (queue != nullptr) {
            clReleaseCommandQueue(queue);
            queue = nullptr;
        }

        if (context != nullptr) {
            clReleaseContext(context);
            context = nullptr;
        }

        current_platform = -1;
    }

    void initialize(int platform) {
        if (current_platform == platform && context != nullptr) {
            return;
        }

        release();

        cl_uint platform_count = 0;

        check_opencl_error(
            clGetPlatformIDs(0, nullptr, &platform_count)
        );

        if (platform < 0 ||
            static_cast<cl_uint>(platform) >= platform_count) {
            throw std::runtime_error("OpenCL platform index out of range");
        }

        std::vector<cl_platform_id> platforms(platform_count);

        check_opencl_error(
            clGetPlatformIDs(platform_count, platforms.data(), nullptr)
        );

        cl_device_id device = nullptr;

        check_opencl_error(
            clGetDeviceIDs(
                platforms[static_cast<std::size_t>(platform)],
                CL_DEVICE_TYPE_GPU,
                1,
                &device,
                nullptr
            )
        );

        cl_int status = CL_SUCCESS;

        context = clCreateContext(
            nullptr, 1, &device, nullptr, nullptr, &status
        );

        check_opencl_error(status);

        queue = clCreateCommandQueue(context, device, 0, &status);

        check_opencl_error(status);

        const char* source = kKernelSource;

        program = clCreateProgramWithSource(
            context, 1, &source, nullptr, &status
        );

        check_opencl_error(status);

        check_opencl_error(
            clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr)
        );

        kernel = clCreateKernel(program, "gelu", &status);

        check_opencl_error(status);

        current_platform = platform;
    }

    void resize_buffer(std::size_t size) {
        if (size <= buffer_capacity) {
            return;
        }

        if (buffer != nullptr) {
            check_opencl_error(clReleaseMemObject(buffer));

            buffer = nullptr;
            buffer_capacity = 0;
        }

        cl_int status = CL_SUCCESS;

        buffer = clCreateBuffer(
            context,
            CL_MEM_READ_WRITE,
            size * sizeof(float),
            nullptr,
            &status
        );

        check_opencl_error(status);

        buffer_capacity = size;
    }
};

OpenCLRuntime& get_opencl_runtime() {
    static OpenCLRuntime runtime;
    return runtime;
}

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }

    const std::size_t size = input.size();

    if (size > static_cast<std::size_t>(
                   std::numeric_limits<int>::max())) {
        throw std::runtime_error("Input vector is too large");
    }

    if (size > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::runtime_error("Input vector size overflow");
    }

    const std::size_t bytes = size * sizeof(float);

    OpenCLRuntime& runtime = get_opencl_runtime();

    runtime.initialize(platform);
    runtime.resize_buffer(size);

    check_opencl_error(
        clEnqueueWriteBuffer(
            runtime.queue,
            runtime.buffer,
            CL_FALSE,
            0,
            bytes,
            input.data(),
            0,
            nullptr,
            nullptr
        )
    );

    const int count = static_cast<int>(size);

    check_opencl_error(
        clSetKernelArg(runtime.kernel, 0, sizeof(cl_mem), &runtime.buffer)
    );

    check_opencl_error(
        clSetKernelArg(runtime.kernel, 1, sizeof(int), &count)
    );

    const std::size_t groups =
        (size + kElementsPerThread - 1) / kElementsPerThread;

    const std::size_t global_size =
        ((groups + kBlockSize - 1) / kBlockSize) * kBlockSize;

    check_opencl_error(
        clEnqueueNDRangeKernel(
            runtime.queue,
            runtime.kernel,
            1,
            nullptr,
            &global_size,
            &kBlockSize,
            0,
            nullptr,
            nullptr
        )
    );

    std::vector<float> output(size);

    check_opencl_error(
        clEnqueueReadBuffer(
            runtime.queue,
            runtime.buffer,
            CL_TRUE,
            0,
            bytes,
            output.data(),
            0,
            nullptr,
            nullptr
        )
    );

    return output;
}
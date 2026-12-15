#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr char kernel_source[] = R"CLC(
__kernel void gelu(__global float* values, ulong count) {
    const size_t index = get_global_id(0);
    if (index < count) {
        const float x = values[index];
        const float argument = 1.5957691216057307f * x *
                               (1.0f + 0.044715f * x * x);
        values[index] = x / (1.0f + exp(-argument));
    }
}
)CLC";

void CheckCL(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": OpenCL status " +
                                 std::to_string(status));
    }
}

class OpenCLState {
public:
    explicit OpenCLState(int platform_index) {
        cl_uint platform_count = 0;
        CheckCL(clGetPlatformIDs(0, nullptr, &platform_count), "Count platforms");
        if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= platform_count) {
            throw std::out_of_range("OpenCL platform index is out of range");
        }
        std::vector<cl_platform_id> platforms(platform_count);
        CheckCL(clGetPlatformIDs(platform_count, platforms.data(), nullptr),
                "List platforms");
        cl_device_id device = nullptr;
        // Request just the first GPU on the selected platform (device 0).
        CheckCL(clGetDeviceIDs(platforms[platform_index], CL_DEVICE_TYPE_GPU,
                               1, &device, nullptr), "Select GPU device 0");

        try {
            cl_int status = CL_SUCCESS;
            context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
            CheckCL(status, "Create context");
            queue = clCreateCommandQueue(context, device, 0, &status);
            CheckCL(status, "Create command queue");
            const char* source = kernel_source;
            const std::size_t length = sizeof(kernel_source) - 1;
            program = clCreateProgramWithSource(context, 1, &source, &length, &status);
            CheckCL(status, "Create GELU program");
            status = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
            if (status != CL_SUCCESS) {
                std::size_t log_size = 0;
                clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                      0, nullptr, &log_size);
                std::string log(log_size, '\0');
                if (log_size != 0) {
                    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                          log_size, &log[0], nullptr);
                }
                throw std::runtime_error("Build GELU program: OpenCL status " +
                                         std::to_string(status) + "\n" + log);
            }
            kernel = clCreateKernel(program, "gelu", &status);
            CheckCL(status, "Create GELU kernel");
        } catch (...) {
            Release();
            throw;
        }
    }

    ~OpenCLState() {
        Release();
    }

    OpenCLState(const OpenCLState&) = delete;
    OpenCLState& operator=(const OpenCLState&) = delete;

    void Reserve(std::size_t bytes) {
        if (bytes <= capacity) {
            return;
        }
        cl_int status = CL_SUCCESS;
        cl_mem next = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &status);
        CheckCL(status, "Allocate GELU buffer");
        if (buffer) clReleaseMemObject(buffer);
        buffer = next;
        capacity = bytes;
    }

    cl_command_queue queue = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem buffer = nullptr;

private:
    cl_context context = nullptr;
    cl_program program = nullptr;
    std::size_t capacity = 0;

    void Release() noexcept {
        if (queue) clFinish(queue);
        if (buffer) clReleaseMemObject(buffer);
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }
};

} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (platform < 0) {
        throw std::out_of_range("OpenCL platform index must be nonnegative");
    }
    if (input.empty()) {
        return {};
    }

    static thread_local std::map<int, std::unique_ptr<OpenCLState>> states;
    auto& cached = states[platform];
    if (!cached) {
        cached = std::make_unique<OpenCLState>(platform);
    }
    OpenCLState& state = *cached;
    const std::size_t bytes = input.size() * sizeof(float);
    state.Reserve(bytes);

    // Keep result alive until queued commands have completed, including on errors.
    std::vector<float> result;
    try {
        CheckCL(clEnqueueWriteBuffer(state.queue, state.buffer, CL_FALSE,
                                     0, bytes, input.data(), 0, nullptr, nullptr),
                "Copy GELU input");
        const cl_ulong count = static_cast<cl_ulong>(input.size());
        CheckCL(clSetKernelArg(state.kernel, 0, sizeof(state.buffer), &state.buffer),
                "Set GELU buffer");
        CheckCL(clSetKernelArg(state.kernel, 1, sizeof(count), &count),
                "Set GELU size");
        const std::size_t local_size = 256;
        const std::size_t global_size = ((input.size() - 1) / local_size + 1) * local_size;
        CheckCL(clEnqueueNDRangeKernel(state.queue, state.kernel, 1, nullptr,
                                       &global_size, &local_size, 0, nullptr, nullptr),
                "Launch GELU kernel");

        result.resize(input.size());
        CheckCL(clEnqueueReadBuffer(state.queue, state.buffer, CL_TRUE,
                                    0, bytes, result.data(), 0, nullptr, nullptr),
                "Copy GELU result");
    } catch (...) {
        clFinish(state.queue);
        throw;
    }
    return result;
}

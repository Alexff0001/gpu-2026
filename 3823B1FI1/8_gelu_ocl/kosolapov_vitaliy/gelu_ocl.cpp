#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif

#include "gelu_ocl.h"

#include <CL/cl.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
    const char* kGeluKernelSource = R"CLC(
__kernel void gelu_kernel(
    __global const float* input,
    __global float* output,
    const ulong element_count) {

    const size_t i = get_global_id(0);
    if ((ulong)i >= element_count) {
        return;
    }

    const float x = input[i];
    const float z = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    const float e = exp(-2.0f * fabs(z));
    const float tanh_z = copysign((1.0f - e) / (1.0f + e), z);

    output[i] = 0.5f * x * (1.0f + tanh_z);
}
)CLC";

    void CheckOpenCL(cl_int status, const char* operation) {
        if (status != CL_SUCCESS) {
            throw std::runtime_error(
                std::string(operation) + " failed with OpenCL error " +
                std::to_string(status));
        }
    }

    class OpenCLRuntime {
    public:
        explicit OpenCLRuntime(int platform_index) {
            try {
                Initialize(platform_index);
            }
            catch (...) {
                Release();
                throw;
            }
        }

        ~OpenCLRuntime() { Release(); }

        OpenCLRuntime(const OpenCLRuntime&) = delete;
        OpenCLRuntime& operator=(const OpenCLRuntime&) = delete;

        void EnsureBuffers(std::size_t bytes) {
            if (bytes <= capacity_ && input_buffer_ != nullptr && output_buffer_ != nullptr) {
                return;
            }

            std::size_t new_capacity = bytes;
            if (capacity_ != 0) {
                if (capacity_ <= std::numeric_limits<std::size_t>::max() / 2) {
                    new_capacity = std::max(bytes, capacity_ * 2);
                }
            }
            else {
                new_capacity = std::max<std::size_t>(bytes, 4096);
            }

            cl_int status = CL_SUCCESS;
            cl_mem new_input = clCreateBuffer(
                context_, CL_MEM_READ_ONLY, new_capacity, nullptr, &status);
            CheckOpenCL(status, "clCreateBuffer(input)");

            cl_mem new_output = clCreateBuffer(
                context_, CL_MEM_WRITE_ONLY, new_capacity, nullptr, &status);
            if (status != CL_SUCCESS) {
                clReleaseMemObject(new_input);
                CheckOpenCL(status, "clCreateBuffer(output)");
            }

            if (input_buffer_ != nullptr) {
                clReleaseMemObject(input_buffer_);
            }
            if (output_buffer_ != nullptr) {
                clReleaseMemObject(output_buffer_);
            }

            input_buffer_ = new_input;
            output_buffer_ = new_output;
            capacity_ = new_capacity;
        }

        cl_context context() const { return context_; }
        cl_command_queue queue() const { return queue_; }
        cl_kernel kernel() const { return kernel_; }
        cl_mem input_buffer() const { return input_buffer_; }
        cl_mem output_buffer() const { return output_buffer_; }
        std::mutex& call_mutex() { return call_mutex_; }

    private:
        void Initialize(int platform_index) {
            cl_uint platform_count = 0;
            CheckOpenCL(
                clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs(count)");
            if (platform_count == 0) {
                throw std::runtime_error("No OpenCL platforms were found");
            }
            if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= platform_count) {
                throw std::out_of_range("OpenCL platform index is out of range");
            }

            std::vector<cl_platform_id> platforms(platform_count);
            CheckOpenCL(
                clGetPlatformIDs(platform_count, platforms.data(), nullptr),
                "clGetPlatformIDs(list)");
            const cl_platform_id platform = platforms[static_cast<std::size_t>(platform_index)];
            cl_uint device_count = 0;
            const cl_int device_status =
                clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count);
            if (device_status == CL_DEVICE_NOT_FOUND || device_count == 0) {
                throw std::runtime_error("No GPU device was found on the selected OpenCL platform");
            }
            CheckOpenCL(device_status, "clGetDeviceIDs(count)");

            std::vector<cl_device_id> devices(device_count);
            CheckOpenCL(
                clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, device_count, devices.data(), nullptr),
                "clGetDeviceIDs(list)");
            const cl_device_id device = devices[0];

            const cl_context_properties properties[] = {
                CL_CONTEXT_PLATFORM,
                reinterpret_cast<cl_context_properties>(platform),
                0
            };

            cl_int status = CL_SUCCESS;
            context_ = clCreateContext(properties, 1, &device, nullptr, nullptr, &status);
            CheckOpenCL(status, "clCreateContext");

            queue_ = clCreateCommandQueue(context_, device, 0, &status);
            CheckOpenCL(status, "clCreateCommandQueue");

            const std::size_t source_length = std::char_traits<char>::length(kGeluKernelSource);
            program_ = clCreateProgramWithSource(
                context_, 1, &kGeluKernelSource, &source_length, &status);
            CheckOpenCL(status, "clCreateProgramWithSource");

            status = clBuildProgram(program_, 1, &device, nullptr, nullptr, nullptr);
            if (status != CL_SUCCESS) {
                std::size_t log_size = 0;
                clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG,
                    0, nullptr, &log_size);
                std::string build_log(log_size, '\0');
                if (log_size != 0) {
                    clGetProgramBuildInfo(program_, device, CL_PROGRAM_BUILD_LOG,
                        log_size, &build_log[0], nullptr);
                }
                throw std::runtime_error(
                    "clBuildProgram failed with OpenCL error " + std::to_string(status) +
                    ". Build log:\n" + build_log);
            }

            kernel_ = clCreateKernel(program_, "gelu_kernel", &status);
            CheckOpenCL(status, "clCreateKernel");
        }

        void Release() noexcept {
            if (input_buffer_ != nullptr) {
                clReleaseMemObject(input_buffer_);
                input_buffer_ = nullptr;
            }
            if (output_buffer_ != nullptr) {
                clReleaseMemObject(output_buffer_);
                output_buffer_ = nullptr;
            }
            if (kernel_ != nullptr) {
                clReleaseKernel(kernel_);
                kernel_ = nullptr;
            }
            if (program_ != nullptr) {
                clReleaseProgram(program_);
                program_ = nullptr;
            }
            if (queue_ != nullptr) {
                clReleaseCommandQueue(queue_);
                queue_ = nullptr;
            }
            if (context_ != nullptr) {
                clReleaseContext(context_);
                context_ = nullptr;
            }
        }

        cl_context context_ = nullptr;
        cl_command_queue queue_ = nullptr;
        cl_program program_ = nullptr;
        cl_kernel kernel_ = nullptr;
        cl_mem input_buffer_ = nullptr;
        cl_mem output_buffer_ = nullptr;
        std::size_t capacity_ = 0;
        std::mutex call_mutex_;
    };

    std::shared_ptr<OpenCLRuntime> GetRuntime(int platform_index) {
        static std::mutex runtimes_mutex;
        static std::map<int, std::shared_ptr<OpenCLRuntime>> runtimes;

        std::lock_guard<std::mutex> lock(runtimes_mutex);
        const auto found = runtimes.find(platform_index);
        if (found != runtimes.end()) {
            return found->second;
        }

        auto runtime = std::make_shared<OpenCLRuntime>(platform_index);
        runtimes.emplace(platform_index, runtime);
        return runtime;
    }

} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }
    if (platform < 0) {
        throw std::invalid_argument("GeluOCL: platform index must be non-negative");
    }

    const std::size_t element_count = input.size();
    if (element_count > static_cast<std::size_t>(std::numeric_limits<cl_ulong>::max())) {
        throw std::length_error("GeluOCL: input is too large for the OpenCL kernel");
    }
    if (element_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::length_error("GeluOCL: input byte size overflow");
    }

    const std::size_t bytes = element_count * sizeof(float);
    std::vector<float> output(element_count);
    const cl_ulong count_arg = static_cast<cl_ulong>(element_count);

    const std::shared_ptr<OpenCLRuntime> runtime = GetRuntime(platform);
    std::lock_guard<std::mutex> lock(runtime->call_mutex());
    runtime->EnsureBuffers(bytes);

    cl_mem input_buffer = runtime->input_buffer();
    cl_mem output_buffer = runtime->output_buffer();
    cl_kernel kernel = runtime->kernel();
    cl_command_queue queue = runtime->queue();

    CheckOpenCL(
        clEnqueueWriteBuffer(queue, input_buffer, CL_FALSE, 0, bytes,
            input.data(), 0, nullptr, nullptr),
        "clEnqueueWriteBuffer");
    CheckOpenCL(
        clSetKernelArg(kernel, 0, sizeof(cl_mem), &input_buffer), "clSetKernelArg(input)");
    CheckOpenCL(
        clSetKernelArg(kernel, 1, sizeof(cl_mem), &output_buffer), "clSetKernelArg(output)");
    CheckOpenCL(
        clSetKernelArg(kernel, 2, sizeof(cl_ulong), &count_arg), "clSetKernelArg(count)");

    constexpr std::size_t local_size = 256;
    const std::size_t global_size =
        ((element_count + local_size - 1) / local_size) * local_size;

    CheckOpenCL(
        clEnqueueNDRangeKernel(queue, kernel, 1, nullptr,
            &global_size, &local_size, 0, nullptr, nullptr),
        "clEnqueueNDRangeKernel");
    CheckOpenCL(
        clEnqueueReadBuffer(queue, output_buffer, CL_TRUE, 0, bytes,
            output.data(), 0, nullptr, nullptr),
        "clEnqueueReadBuffer");

    return output;
}

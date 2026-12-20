#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <cstddef>
#include <vector>

namespace {

const char* kKernelSource = R"CLC(
__kernel void gelu_vec4(__global float4* data, const ulong vec_count) {
    const ulong idx = get_global_id(0);
    if (idx < vec_count) {
        const float4 x = data[idx];
        const float4 arg = -1.5957691216f * x * (1.0f + 0.044715f * x * x);
        data[idx] = x / (1.0f + exp(arg));
    }
}

__kernel void gelu_tail(__global float* data, const ulong start, const ulong total) {
    const ulong idx = start + get_global_id(0);
    if (idx < total) {
        const float x = data[idx];
        const float arg = -1.5957691216f * x * (1.0f + 0.044715f * x * x);
        data[idx] = x / (1.0f + exp(arg));
    }
}
)CLC";

class OclContext {
public:
    int current_platform = -1;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel_vec4 = nullptr;
    cl_kernel kernel_tail = nullptr;
    cl_mem buffer = nullptr;
    std::size_t capacity_bytes = 0;

    bool Init(int platform_idx) {
        if (context != nullptr && current_platform == platform_idx) {
            return true;
        }
        Release();

        cl_uint num_platforms = 0;
        if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS ||
            num_platforms == 0 ||
            platform_idx < 0 ||
            static_cast<cl_uint>(platform_idx) >= num_platforms) {
            return false;
        }

        std::vector<cl_platform_id> platforms(num_platforms);
        clGetPlatformIDs(num_platforms, platforms.data(), nullptr);
        cl_platform_id selected_platform = platforms[platform_idx];

        cl_uint num_devices = 0;
        cl_device_type device_type = CL_DEVICE_TYPE_GPU;
        if (clGetDeviceIDs(selected_platform, device_type, 0, nullptr, &num_devices) != CL_SUCCESS ||
            num_devices == 0) {
            device_type = CL_DEVICE_TYPE_ALL;
            if (clGetDeviceIDs(selected_platform, device_type, 0, nullptr, &num_devices) != CL_SUCCESS ||
                num_devices == 0) {
                return false;
            }
        }

        std::vector<cl_device_id> devices(num_devices);
        clGetDeviceIDs(selected_platform, device_type, num_devices, devices.data(), nullptr);
        cl_device_id device = devices[0];

        cl_int err = CL_SUCCESS;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        if (err != CL_SUCCESS) {
            return false;
        }

        queue = clCreateCommandQueue(context, device, 0, &err);
        if (err != CL_SUCCESS) {
            Release();
            return false;
        }

        program = clCreateProgramWithSource(context, 1, &kKernelSource, nullptr, &err);
        if (err != CL_SUCCESS) {
            Release();
            return false;
        }

        if (clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr) != CL_SUCCESS) {
            Release();
            return false;
        }

        kernel_vec4 = clCreateKernel(program, "gelu_vec4", &err);
        kernel_tail = clCreateKernel(program, "gelu_tail", &err);
        if (err != CL_SUCCESS) {
            Release();
            return false;
        }

        current_platform = platform_idx;
        return true;
    }

    cl_mem GetBuffer(std::size_t required_bytes) {
        if (required_bytes > capacity_bytes) {
            if (buffer != nullptr) {
                clReleaseMemObject(buffer);
            }
            cl_int err = CL_SUCCESS;
            buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, required_bytes, nullptr, &err);
            capacity_bytes = (err == CL_SUCCESS) ? required_bytes : 0;
        }
        return buffer;
    }

    void Release() {
        if (buffer != nullptr) {
            clReleaseMemObject(buffer);
            buffer = nullptr;
            capacity_bytes = 0;
        }
        if (kernel_vec4 != nullptr) {
            clReleaseKernel(kernel_vec4);
            kernel_vec4 = nullptr;
        }
        if (kernel_tail != nullptr) {
            clReleaseKernel(kernel_tail);
            kernel_tail = nullptr;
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

    ~OclContext() {
        Release();
    }
};

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const std::size_t size = input.size();
    if (size == 0) {
        return {};
    }

    static OclContext ctx;
    if (!ctx.Init(platform)) {
        return {};
    }

    const std::size_t bytes = size * sizeof(float);
    cl_mem d_data = ctx.GetBuffer(bytes);

    clEnqueueWriteBuffer(ctx.queue, d_data, CL_FALSE, 0, bytes, input.data(), 0, nullptr, nullptr);

    const cl_ulong vec_count = static_cast<cl_ulong>(size / 4);
    if (vec_count > 0) {
        clSetKernelArg(ctx.kernel_vec4, 0, sizeof(cl_mem), &d_data);
        clSetKernelArg(ctx.kernel_vec4, 1, sizeof(cl_ulong), &vec_count);

        const std::size_t local_size = 256;
        const std::size_t global_size = ((static_cast<std::size_t>(vec_count) + local_size - 1) / local_size) * local_size;
        clEnqueueNDRangeKernel(ctx.queue, ctx.kernel_vec4, 1, nullptr, &global_size, &local_size, 0, nullptr, nullptr);
    }

    const cl_ulong tail_start = vec_count * 4;
    if (tail_start < size) {
        const cl_ulong total = static_cast<cl_ulong>(size);
        clSetKernelArg(ctx.kernel_tail, 0, sizeof(cl_mem), &d_data);
        clSetKernelArg(ctx.kernel_tail, 1, sizeof(cl_ulong), &tail_start);
        clSetKernelArg(ctx.kernel_tail, 2, sizeof(cl_ulong), &total);

        const std::size_t tail_count = static_cast<std::size_t>(total - tail_start);
        clEnqueueNDRangeKernel(ctx.queue, ctx.kernel_tail, 1, nullptr, &tail_count, nullptr, 0, nullptr, nullptr);
    }

    std::vector<float> result(size);

    clEnqueueReadBuffer(ctx.queue, d_data, CL_TRUE, 0, bytes, result.data(), 0, nullptr, nullptr);

    return result;
}

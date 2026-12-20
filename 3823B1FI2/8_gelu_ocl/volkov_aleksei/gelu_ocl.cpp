#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <cstddef>
#include <thread>

namespace {

const char* kKernelSource = R"(
__kernel void gelu_kernel(__global float* data, ulong n) {
    size_t i = get_global_id(0);
    if (i < (size_t)n) {
        float x = data[i];
        float u = x * (1.5957691216f + 0.0713548163f * x * x);
        data[i] = x / (1.0f + exp(-u));
    }
}
)";

struct OclRuntime {
    int active_platform = -1;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem buffer = nullptr;
    size_t capacity = 0;
    size_t local_size = 256;

    void ReleaseAll() {
        if (buffer != nullptr) {
            clReleaseMemObject(buffer);
            buffer = nullptr;
        }
        capacity = 0;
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
        active_platform = -1;
    }

    bool Init(int platform_idx) {
        if (context != nullptr && active_platform == platform_idx) {
            return true;
        }
        ReleaseAll();

        cl_uint num_platforms = 0;
        if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS ||
            platform_idx < 0 ||
            static_cast<cl_uint>(platform_idx) >= num_platforms) {
            return false;
        }

        std::vector<cl_platform_id> platforms(num_platforms);
        if (clGetPlatformIDs(num_platforms, platforms.data(), nullptr) != CL_SUCCESS) {
            return false;
        }

        cl_uint num_devices = 0;
        if (clGetDeviceIDs(platforms[platform_idx], CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devices) != CL_SUCCESS ||
            num_devices == 0) {
            return false;
        }

        std::vector<cl_device_id> devices(num_devices);
        if (clGetDeviceIDs(platforms[platform_idx], CL_DEVICE_TYPE_GPU, num_devices, devices.data(), nullptr) != CL_SUCCESS) {
            return false;
        }
        cl_device_id device = devices[0];

        cl_int err = CL_SUCCESS;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        if (err != CL_SUCCESS) {
            ReleaseAll();
            return false;
        }

        queue = clCreateCommandQueue(context, device, 0, &err);
        if (err != CL_SUCCESS) {
            ReleaseAll();
            return false;
        }

        program = clCreateProgramWithSource(context, 1, &kKernelSource, nullptr, &err);
        if (err != CL_SUCCESS) {
            ReleaseAll();
            return false;
        }

        if (clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr) != CL_SUCCESS) {
            ReleaseAll();
            return false;
        }

        kernel = clCreateKernel(program, "gelu_kernel", &err);
        if (err != CL_SUCCESS) {
            ReleaseAll();
            return false;
        }

        size_t max_wg = 0;
        if (clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                                     sizeof(size_t), &max_wg, nullptr) == CL_SUCCESS &&
            max_wg > 0) {
            local_size = (max_wg < 256) ? max_wg : 256;
        } else {
            local_size = 256;
        }

        active_platform = platform_idx;
        return true;
    }

    cl_mem GetBuffer(size_t count) {
        if (count > capacity) {
            if (buffer != nullptr) {
                clReleaseMemObject(buffer);
                buffer = nullptr;
            }
            cl_int err = CL_SUCCESS;
            buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, count * sizeof(float), nullptr, &err);
            capacity = (err == CL_SUCCESS) ? count : 0;
        }
        return buffer;
    }

    ~OclRuntime() {
        ReleaseAll();
    }
};

OclRuntime g_ocl;

}

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const size_t n = input.size();
    if (n == 0) {
        return {};
    }

    if (!g_ocl.Init(platform)) {
        return {};
    }

    const size_t bytes = n * sizeof(float);
    cl_mem d_buf = g_ocl.GetBuffer(n);

    std::vector<float> output;
    std::thread alloc_thread([&output, n] { output.resize(n); });

    clEnqueueWriteBuffer(g_ocl.queue, d_buf, CL_FALSE, 0, bytes, input.data(), 0, nullptr, nullptr);

    cl_ulong count = static_cast<cl_ulong>(n);
    clSetKernelArg(g_ocl.kernel, 0, sizeof(cl_mem), &d_buf);
    clSetKernelArg(g_ocl.kernel, 1, sizeof(cl_ulong), &count);

    const size_t local = g_ocl.local_size;
    const size_t global = ((n + local - 1) / local) * local;
    clEnqueueNDRangeKernel(g_ocl.queue, g_ocl.kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    clFlush(g_ocl.queue);

    alloc_thread.join();

    clEnqueueReadBuffer(g_ocl.queue, d_buf, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr);

    return output;
}

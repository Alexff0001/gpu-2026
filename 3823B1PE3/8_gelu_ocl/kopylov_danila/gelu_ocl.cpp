#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>

#include <algorithm>
#include <cstddef>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

const char* GELU_KERNEL_SRC = R"CLC(
__kernel void gelu_kernel(__global float4* data4, __global float* data,
                          unsigned int n4, unsigned int n) {
    unsigned int idx = get_global_id(0);
    if (idx < n4) {
        float4 x = data4[idx];
        float4 z = x * (-1.59576912f - 0.071354816f * x * x);
        float4 zc = clamp(z, (float4)(-87.0f), (float4)(88.0f));
        float4 y = x / (1.0f + exp(zc));
        y = select(y, (float4)(0.0f), z > 88.0f);
        y = select(y, x, z < -87.0f);
        data4[idx] = y;
    }
    if (idx == 0) {
        for (unsigned int i = n4 * 4u; i < n; ++i) {
            float x = data[i];
            float z = x * (-1.59576912f - 0.071354816f * x * x);
            if (z > 88.0f) {
                data[i] = 0.0f;
            } else if (z < -87.0f) {
                data[i] = x;
            } else {
                data[i] = x / (1.0f + exp(z));
            }
        }
    }
}
)CLC";

struct OclState {
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem d_buf = nullptr;
    size_t capacity = 0;
    bool initialized = false;

    void Init(int platform_idx) {
        if (initialized) {
            return;
        }
        cl_uint num_platforms = 0;
        clGetPlatformIDs(0, nullptr, &num_platforms);
        std::vector<cl_platform_id> platforms(num_platforms);
        clGetPlatformIDs(num_platforms, platforms.data(), nullptr);
        cl_platform_id plat = platforms[platform_idx];

        cl_uint num_devices = 0;
        clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devices);
        std::vector<cl_device_id> devices(num_devices);
        clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, num_devices, devices.data(), nullptr);
        cl_device_id dev = devices[0];

        cl_int err = CL_SUCCESS;
        context = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
        queue = clCreateCommandQueue(context, dev, 0, &err);
        program = clCreateProgramWithSource(context, 1, &GELU_KERNEL_SRC, nullptr, &err);
        clBuildProgram(program, 1, &dev, "-cl-mad-enable", nullptr, nullptr);
        kernel = clCreateKernel(program, "gelu_kernel", &err);
        initialized = true;
    }

    void EnsureBuffer(size_t bytes) {
        if (bytes > capacity) {
            if (d_buf != nullptr) {
                clReleaseMemObject(d_buf);
            }
            cl_int err = CL_SUCCESS;
            d_buf = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
            capacity = bytes;
        }
    }
};

}

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }

    static std::unordered_map<int, OclState> states;
    OclState& state = states[platform];
    state.Init(platform);

    const size_t n = input.size();
    const size_t bytes = n * sizeof(float);
    state.EnsureBuffer(bytes);

    const cl_uint n4 = static_cast<cl_uint>(n / 4);
    const cl_uint n_u = static_cast<cl_uint>(n);
    clSetKernelArg(state.kernel, 0, sizeof(cl_mem), &state.d_buf);
    clSetKernelArg(state.kernel, 1, sizeof(cl_mem), &state.d_buf);
    clSetKernelArg(state.kernel, 2, sizeof(cl_uint), &n4);
    clSetKernelArg(state.kernel, 3, sizeof(cl_uint), &n_u);

    const size_t local_size = 256;
    const size_t n_work = std::max<size_t>(1, n4);
    const size_t global_size = ((n_work + local_size - 1) / local_size) * local_size;

    std::vector<float> result;
    if (n >= 65536) {
        std::thread alloc_thread([&]() { result.resize(n); });
        clEnqueueWriteBuffer(state.queue, state.d_buf, CL_FALSE, 0, bytes,
                             input.data(), 0, nullptr, nullptr);
        clEnqueueNDRangeKernel(state.queue, state.kernel, 1, nullptr,
                               &global_size, &local_size, 0, nullptr, nullptr);
        clFlush(state.queue);
        alloc_thread.join();
    } else {
        clEnqueueWriteBuffer(state.queue, state.d_buf, CL_FALSE, 0, bytes,
                             input.data(), 0, nullptr, nullptr);
        clEnqueueNDRangeKernel(state.queue, state.kernel, 1, nullptr,
                               &global_size, &local_size, 0, nullptr, nullptr);
        clFlush(state.queue);
        result.resize(n);
    }

    clEnqueueReadBuffer(state.queue, state.d_buf, CL_TRUE, 0, bytes,
                        result.data(), 0, nullptr, nullptr);

    return result;
}

#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <stdexcept>
#include <string>

namespace {

// GELU(x) = x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 x^3)))
const char* kGeluKernelSource = R"CLC(
__kernel void gelu4(__global const float4* in, __global float4* out,
                    const uint n4) {
    const float k0 = -2.0f * 0.7978845608028654f;
    const float k1 = -2.0f * 0.7978845608028654f * 0.044715f;
    uint i = get_global_id(0);
    if (i < n4) {
        float4 x = in[i];
        float4 t = x * (k0 + k1 * x * x);
        out[i] = native_divide(x, 1.0f + native_exp(t));
    }
}

__kernel void gelu1(__global const float* in, __global float* out,
                    const uint start, const uint n) {
    const float k0 = -2.0f * 0.7978845608028654f;
    const float k1 = -2.0f * 0.7978845608028654f * 0.044715f;
    uint i = start + get_global_id(0);
    if (i < n) {
        float x = in[i];
        out[i] = x / (1.0f + exp(x * (k0 + k1 * x * x)));
    }
}
)CLC";

void Check(cl_int err, const char* what) {
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed, error " +
                                 std::to_string(err));
    }
}

// All OpenCL boilerplate is done once and reused between calls.
struct OclState {
    int platform_index = -1;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel k4 = nullptr;
    cl_kernel k1 = nullptr;
    cl_mem in = nullptr;
    cl_mem out = nullptr;
    size_t capacity = 0;

    void Release() {
        if (in) clReleaseMemObject(in);
        if (out) clReleaseMemObject(out);
        if (k4) clReleaseKernel(k4);
        if (k1) clReleaseKernel(k1);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
        *this = OclState();
    }

    void Init(int platform) {
        if (platform_index == platform && context) return;
        Release();

        cl_uint num_platforms = 0;
        Check(clGetPlatformIDs(0, nullptr, &num_platforms), "clGetPlatformIDs");
        if (platform < 0 || (cl_uint)platform >= num_platforms) {
            throw std::runtime_error("invalid OpenCL platform index");
        }
        cl_platform_id* platforms = new cl_platform_id[num_platforms];
        clGetPlatformIDs(num_platforms, platforms, nullptr);
        cl_platform_id pid = platforms[platform];
        delete[] platforms;

        cl_uint num_devices = 0;
        Check(clGetDeviceIDs(pid, CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devices),
              "clGetDeviceIDs");
        cl_device_id* devices = new cl_device_id[num_devices];
        clGetDeviceIDs(pid, CL_DEVICE_TYPE_GPU, num_devices, devices, nullptr);
        cl_device_id device = devices[0];  // device 0
        delete[] devices;

        cl_int err;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        Check(err, "clCreateContext");
        queue = clCreateCommandQueue(context, device, 0, &err);
        Check(err, "clCreateCommandQueue");

        program = clCreateProgramWithSource(context, 1, &kGeluKernelSource,
                                            nullptr, &err);
        Check(err, "clCreateProgramWithSource");
        err = clBuildProgram(program, 1, &device,
                             "-cl-fast-relaxed-math -cl-mad-enable", nullptr,
                             nullptr);
        if (err != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0,
                                  nullptr, &log_size);
            std::string log(log_size, '\0');
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                                  log_size, &log[0], nullptr);
            throw std::runtime_error("clBuildProgram failed: " + log);
        }
        k4 = clCreateKernel(program, "gelu4", &err);
        Check(err, "clCreateKernel(gelu4)");
        k1 = clCreateKernel(program, "gelu1", &err);
        Check(err, "clCreateKernel(gelu1)");

        platform_index = platform;
    }

    void Reserve(size_t n) {
        if (n <= capacity) return;
        if (in) clReleaseMemObject(in);
        if (out) clReleaseMemObject(out);
        cl_int err;
        in = clCreateBuffer(context, CL_MEM_READ_ONLY, n * sizeof(float),
                            nullptr, &err);
        Check(err, "clCreateBuffer(in)");
        out = clCreateBuffer(context, CL_MEM_WRITE_ONLY, n * sizeof(float),
                             nullptr, &err);
        Check(err, "clCreateBuffer(out)");
        capacity = n;
    }
};

OclState g_state;

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const size_t n = input.size();
    if (n == 0) return {};

    g_state.Init(platform);
    g_state.Reserve(n);

    cl_command_queue q = g_state.queue;
    Check(clEnqueueWriteBuffer(q, g_state.in, CL_FALSE, 0, n * sizeof(float),
                               input.data(), 0, nullptr, nullptr),
          "clEnqueueWriteBuffer");

    const cl_uint n4 = static_cast<cl_uint>(n / 4);
    const size_t local = 256;
    if (n4 > 0) {
        clSetKernelArg(g_state.k4, 0, sizeof(cl_mem), &g_state.in);
        clSetKernelArg(g_state.k4, 1, sizeof(cl_mem), &g_state.out);
        clSetKernelArg(g_state.k4, 2, sizeof(cl_uint), &n4);
        size_t global = ((n4 + local - 1) / local) * local;
        Check(clEnqueueNDRangeKernel(q, g_state.k4, 1, nullptr, &global,
                                     &local, 0, nullptr, nullptr),
              "clEnqueueNDRangeKernel(gelu4)");
    }
    const cl_uint start = n4 * 4;
    const cl_uint total = static_cast<cl_uint>(n);
    if (start < total) {
        clSetKernelArg(g_state.k1, 0, sizeof(cl_mem), &g_state.in);
        clSetKernelArg(g_state.k1, 1, sizeof(cl_mem), &g_state.out);
        clSetKernelArg(g_state.k1, 2, sizeof(cl_uint), &start);
        clSetKernelArg(g_state.k1, 3, sizeof(cl_uint), &total);
        size_t global = 4;
        Check(clEnqueueNDRangeKernel(q, g_state.k1, 1, nullptr, &global,
                                     nullptr, 0, nullptr, nullptr),
              "clEnqueueNDRangeKernel(gelu1)");
    }
    clFlush(q);

    // Host allocation overlaps with GPU work.
    std::vector<float> output(n);

    Check(clEnqueueReadBuffer(q, g_state.out, CL_TRUE, 0, n * sizeof(float),
                              output.data(), 0, nullptr, nullptr),
          "clEnqueueReadBuffer");
    return output;
}

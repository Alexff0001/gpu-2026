#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>

static const char* kGeluKernelSource = R"CLC(
__kernel void gelu4(__global float4* data, const ulong offset, const ulong count)
{
    __global float4* p = data + offset;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong i = get_global_id(0); i < count; i += stride) {
        const float4 x = p[i];
        const float4 u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        p[i] = x / (1.0f + exp(-2.0f * u));
    }
}
)CLC";

namespace {

void Check(cl_int err, const char* what) {
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("OpenCL error ") + std::to_string(err) +
                                 " in " + what);
    }
}

struct Context {
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem buffer = nullptr;
    size_t capacity = 0;  // in floats
};

Context CreateContext(int platform_index) {
    cl_uint platform_count = 0;
    Check(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs");
    if (platform_count == 0) throw std::runtime_error("no OpenCL platforms");
    std::vector<cl_platform_id> platforms(platform_count);
    Check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs");
    if (platform_index < 0 || platform_index >= static_cast<int>(platform_count)) {
        platform_index = 0;
    }
    cl_platform_id plat = platforms[platform_index];

    cl_device_id device = nullptr;
    cl_int err = clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
    if (err != CL_SUCCESS) {
        Check(clGetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &device, nullptr), "clGetDeviceIDs");
    }

    Context ctx;
    ctx.context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    Check(err, "clCreateContext");
    ctx.queue = clCreateCommandQueue(ctx.context, device, 0, &err);
    Check(err, "clCreateCommandQueue");
    ctx.program = clCreateProgramWithSource(ctx.context, 1, &kGeluKernelSource, nullptr, &err);
    Check(err, "clCreateProgramWithSource");
    err = clBuildProgram(ctx.program, 1, &device, "-cl-mad-enable", nullptr, nullptr);
    Check(err, "clBuildProgram");
    ctx.kernel = clCreateKernel(ctx.program, "gelu4", &err);
    Check(err, "clCreateKernel");
    return ctx;
}

Context& GetContext(int platform) {
    static std::map<int, Context> contexts;
    auto it = contexts.find(platform);
    if (it == contexts.end()) {
        it = contexts.emplace(platform, CreateContext(platform)).first;
    }
    return it->second;
}

void EnsureBuffer(Context& ctx, size_t floats) {
    if (ctx.capacity >= floats) return;
    if (ctx.buffer) clReleaseMemObject(ctx.buffer);
    cl_int err = CL_SUCCESS;
    ctx.buffer = clCreateBuffer(ctx.context, CL_MEM_READ_WRITE, floats * sizeof(float),
                                nullptr, &err);
    Check(err, "clCreateBuffer");
    ctx.capacity = floats;
}

inline float GeluHost(float x) {
    const float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return x / (1.0f + std::exp(-2.0f * u));
}

std::vector<float> GeluOnDevice(const std::vector<float>& input, int platform) {
    const size_t n = input.size();
    const size_t n4 = n / 4;
    std::vector<float> output;

    Context& ctx = GetContext(platform);
    if (n4 > 0) EnsureBuffer(ctx, n4 * 4);

    std::thread allocator([&output, n]() { output.resize(n); });

    const size_t kChunkVecs = size_t(1) << 21;
    const float* h_in = input.data();
    cl_int err = CL_SUCCESS;
    std::string failure;

    try {
        for (size_t v = 0; v < n4; v += kChunkVecs) {
            const size_t cnt = std::min(kChunkVecs, n4 - v);
            err = clEnqueueWriteBuffer(ctx.queue, ctx.buffer, CL_FALSE, v * 4 * sizeof(float),
                                       cnt * 4 * sizeof(float), h_in + v * 4, 0, nullptr, nullptr);
            Check(err, "clEnqueueWriteBuffer");

            cl_ulong offset = static_cast<cl_ulong>(v);
            cl_ulong count = static_cast<cl_ulong>(cnt);
            Check(clSetKernelArg(ctx.kernel, 0, sizeof(cl_mem), &ctx.buffer), "clSetKernelArg0");
            Check(clSetKernelArg(ctx.kernel, 1, sizeof(cl_ulong), &offset), "clSetKernelArg1");
            Check(clSetKernelArg(ctx.kernel, 2, sizeof(cl_ulong), &count), "clSetKernelArg2");
            const size_t local = 256;
            size_t global = std::min<size_t>((cnt + local - 1) / local * local, local * 8192);
            Check(clEnqueueNDRangeKernel(ctx.queue, ctx.kernel, 1, nullptr, &global, &local,
                                         0, nullptr, nullptr), "clEnqueueNDRangeKernel");
        }
    } catch (const std::exception& e) {
        failure = e.what();
    }

    allocator.join();
    if (!failure.empty()) {
        clFinish(ctx.queue);
        throw std::runtime_error(failure);
    }
    float* h_out = output.data();

    for (size_t v = 0; v < n4; v += kChunkVecs) {
        const size_t cnt = std::min(kChunkVecs, n4 - v);
        Check(clEnqueueReadBuffer(ctx.queue, ctx.buffer, CL_FALSE, v * 4 * sizeof(float),
                                  cnt * 4 * sizeof(float), h_out + v * 4, 0, nullptr, nullptr),
              "clEnqueueReadBuffer");
    }

    for (size_t i = n4 * 4; i < n; ++i) h_out[i] = GeluHost(h_in[i]);

    Check(clFinish(ctx.queue), "clFinish");
    return output;
}

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) return std::vector<float>();
    try {
        return GeluOnDevice(input, platform);
    } catch (const std::exception&) {
        std::vector<float> result(input.size());
        for (size_t i = 0; i < input.size(); ++i) result[i] = GeluHost(input[i]);
        return result;
    }
}

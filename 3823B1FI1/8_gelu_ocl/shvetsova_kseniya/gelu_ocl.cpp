#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 200
#include <CL/cl.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr const char* kGeluKernelSource = R"CLC(
__kernel void gelu_vec4(
__global const float4* input,
__global float4* output,
ulong vec_count
) {
ulong gid = (ulong)get_global_id(0);
if (gid >= vec_count) {
return;
}

float4 x = input[gid];
float4 e = native_exp(-1.702f * x);
float4 y = x / (1.0f + e);
output[gid] = y;
}

__kernel void gelu_tail(
__global const float* input,
__global float* output,
ulong offset,
ulong total
) {
ulong idx = offset + (ulong)get_global_id(0);
if (idx >= total) {
return;
}

float x = input[idx];
float e = native_exp(-1.702f * x);
output[idx] = x / (1.0f + e);
}
)CLC";

void CheckCL(cl_int err, const char* msg) {
if (err != CL_SUCCESS) {
throw std::runtime_error(std::string(msg) + " (error " + std::to_string(err) + ")");
}
}

struct OclContext {
cl_platform_id platform_id = nullptr;
cl_device_id device_id = nullptr;
cl_context context = nullptr;
cl_command_queue queue = nullptr;
cl_program program = nullptr;
cl_kernel kernel_vec4 = nullptr;
cl_kernel kernel_tail = nullptr;

cl_mem buf_in = nullptr;
cl_mem buf_out = nullptr;
cl_mem pinned_in_mem = nullptr;
cl_mem pinned_out_mem = nullptr;
float* pinned_in_ptr = nullptr;
float* pinned_out_ptr = nullptr;
std::size_t capacity_elems = 0;

explicit OclContext(int platform_idx) {
    if (platform_idx < 0) {
        throw std::invalid_argument("platform must be non-negative");
    }

    cl_uint platform_count = 0;
    CheckCL(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs count failed");
    if (static_cast<cl_uint>(platform_idx) >= platform_count) {
        throw std::out_of_range("OpenCL platform index out of range");
    }

    std::vector<cl_platform_id> platforms(platform_count);
    CheckCL(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs failed");
    platform_id = platforms[platform_idx];

    cl_uint device_count = 0;
    cl_int err = clGetDeviceIDs(platform_id, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count);
    if (err != CL_SUCCESS || device_count == 0) {
        throw std::runtime_error("No CL_DEVICE_GPU found on selected platform");
    }

    std::vector<cl_device_id> devices(device_count);
    CheckCL(
        clGetDeviceIDs(platform_id, CL_DEVICE_TYPE_GPU, device_count, devices.data(), nullptr),
        "clGetDeviceIDs failed"
    );
    device_id = devices[0];

    cl_context_properties props[] = {
        CL_CONTEXT_PLATFORM,
        reinterpret_cast<cl_context_properties>(platform_id),
        0
    };
    context = clCreateContext(props, 1, &device_id, nullptr, nullptr, &err);
    CheckCL(err, "clCreateContext failed");
#if defined(CL_VERSION_2_0)
cl_queue_properties qprops[] = {
CL_QUEUE_PROPERTIES,
CL_QUEUE_PROFILING_ENABLE,
0
};
queue = clCreateCommandQueueWithProperties(context, device_id, qprops, &err);
if (err != CL_SUCCESS) {
#if defined(CL_QUEUE_PROPERTIES)
queue = clCreateCommandQueue(context, device_id, CL_QUEUE_PROFILING_ENABLE, &err);
#endif
}
#else
queue = clCreateCommandQueue(context, device_id, CL_QUEUE_PROFILING_ENABLE, &err);
#endif
CheckCL(err, "clCreateCommandQueue failed");

    const char* src = kGeluKernelSource;
    const std::size_t len = std::strlen(kGeluKernelSource);
    program = clCreateProgramWithSource(context, 1, &src, &len, &err);
    CheckCL(err, "clCreateProgramWithSource failed");

    err = clBuildProgram(program, 1, &device_id, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::size_t log_size = 0;
        clGetProgramBuildInfo(program, device_id, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::string log(log_size, '\0');
        if (log_size > 0) {
            clGetProgramBuildInfo(program, device_id, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
        }
        throw std::runtime_error("clBuildProgram failed:\n" + log);}

    kernel_vec4 = clCreateKernel(program, "gelu_vec4", &err);
    CheckCL(err, "clCreateKernel(gelu_vec4) failed");

    kernel_tail = clCreateKernel(program, "gelu_tail", &err);
    CheckCL(err, "clCreateKernel(gelu_tail) failed");
}

~OclContext() {
    if (queue) {
        clFinish(queue);
    }
    ReleaseBuffers();
    if (kernel_vec4) clReleaseKernel(kernel_vec4);
    if (kernel_tail) clReleaseKernel(kernel_tail);
    if (program) clReleaseProgram(program);
    if (queue) clReleaseCommandQueue(queue);
    if (context) clReleaseContext(context);
}

OclContext(const OclContext&) = delete;
OclContext& operator=(const OclContext&) = delete;

void ReleaseBuffers() {
    if (pinned_in_mem && pinned_in_ptr) {
        clEnqueueUnmapMemObject(queue, pinned_in_mem, pinned_in_ptr, 0, nullptr, nullptr);
        pinned_in_ptr = nullptr;
    }
    if (pinned_out_mem && pinned_out_ptr) {
        clEnqueueUnmapMemObject(queue, pinned_out_mem, pinned_out_ptr, 0, nullptr, nullptr);
        pinned_out_ptr = nullptr;
    }
    if (queue && (pinned_in_mem || pinned_out_mem)) {
        clFinish(queue);
    }
    if (pinned_in_mem) { clReleaseMemObject(pinned_in_mem); pinned_in_mem = nullptr; }
    if (pinned_out_mem) { clReleaseMemObject(pinned_out_mem); pinned_out_mem = nullptr; }
    if (buf_in) { clReleaseMemObject(buf_in); buf_in = nullptr; }
    if (buf_out) { clReleaseMemObject(buf_out); buf_out = nullptr; }
    capacity_elems = 0;
}

void EnsureCapacity(std::size_t elems) {
    if (elems <= capacity_elems && buf_in && buf_out && pinned_in_ptr && pinned_out_ptr) {
        return;
    }

    ReleaseBuffers();

    const std::size_t bytes = elems * sizeof(float);
    cl_int err = CL_SUCCESS;

    buf_in = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, nullptr, &err);
    CheckCL(err, "clCreateBuffer(buf_in) failed");

    buf_out = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &err);
    CheckCL(err, "clCreateBuffer(buf_out) failed");

    pinned_in_mem = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, bytes, nullptr, &err);
    CheckCL(err, "clCreateBuffer(pinned_in_mem) failed");

    pinned_out_mem = clCreateBuffer(context, CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR, bytes, nullptr, &err);
    CheckCL(err, "clCreateBuffer(pinned_out_mem) failed");

    pinned_in_ptr = static_cast<float*>(
        clEnqueueMapBuffer(queue, pinned_in_mem, CL_TRUE, CL_MAP_WRITE, 0, bytes, 0, nullptr, nullptr, &err)
    );
    CheckCL(err, "clEnqueueMapBuffer(pinned_in_mem) failed");

    pinned_out_ptr = static_cast<float*>(
        clEnqueueMapBuffer(queue, pinned_out_mem, CL_TRUE, CL_MAP_READ, 0, bytes, 0, nullptr, nullptr, &err)
    );
    CheckCL(err, "clEnqueueMapBuffer(pinned_out_mem) failed");

    capacity_elems = elems;
}
};

OclContext& GetContext(int platform) {
static std::mutex mtx;
static std::unordered_map<int, std::unique_ptr<OclContext>> cache;

std::lock_guard<std::mutex> lock(mtx);
auto it = cache.find(platform);
if (it == cache.end()) {
    auto ctx = std::make_unique<OclContext>(platform);
    OclContext* raw = ctx.get();
    cache.emplace(platform, std::move(ctx));
    return *raw;
}
return *it->second;
}

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
const std::size_t n = input.size();
if (n == 0) {
return {};
}

OclContext& ctx = GetContext(platform);
ctx.EnsureCapacity(n);

const std::size_t bytes = n * sizeof(float);
std::memcpy(ctx.pinned_in_ptr, input.data(), bytes);

CheckCL(
    clEnqueueWriteBuffer(ctx.queue, ctx.buf_in, CL_FALSE, 0, bytes, ctx.pinned_in_ptr, 0, nullptr, nullptr),
    "clEnqueueWriteBuffer failed"
);

const std::size_t local_size = 256;
const std::size_t vec_count = n / 4;

if (vec_count > 0) {
    const cl_ulong vec_count_cl = static_cast<cl_ulong>(vec_count);
    CheckCL(clSetKernelArg(ctx.kernel_vec4, 0, sizeof(cl_mem), &ctx.buf_in), "setArg 0 failed");
    CheckCL(clSetKernelArg(ctx.kernel_vec4, 1, sizeof(cl_mem), &ctx.buf_out), "setArg 1 failed");
    CheckCL(clSetKernelArg(ctx.kernel_vec4, 2, sizeof(cl_ulong), &vec_count_cl), "setArg 2 failed");

    const std::size_t global_vec = ((vec_count + local_size - 1) / local_size) * local_size;
    CheckCL(
        clEnqueueNDRangeKernel(ctx.queue, ctx.kernel_vec4, 1, nullptr, &global_vec, &local_size, 0, nullptr, nullptr),
        "clEnqueueNDRangeKernel(gelu_vec4) failed"
    );
}

const std::size_t tail_offset = vec_count * 4;
if (tail_offset < n) {
    const cl_ulong offset_cl = static_cast<cl_ulong>(tail_offset);
    const cl_ulong total_cl = static_cast<cl_ulong>(n);
    CheckCL(clSetKernelArg(ctx.kernel_tail, 0, sizeof(cl_mem), &ctx.buf_in), "setArg tail 0 failed");
    CheckCL(clSetKernelArg(ctx.kernel_tail, 1, sizeof(cl_mem), &ctx.buf_out), "setArg tail 1 failed");
    CheckCL(clSetKernelArg(ctx.kernel_tail, 2, sizeof(cl_ulong), &offset_cl), "setArg tail 2 failed");
    CheckCL(clSetKernelArg(ctx.kernel_tail, 3, sizeof(cl_ulong), &total_cl), "setArg tail 3 failed");

    const std::size_t tail_count = n - tail_offset;
    const std::size_t global_tail = ((tail_count + local_size - 1) / local_size) * local_size;
    CheckCL(
        clEnqueueNDRangeKernel(ctx.queue, ctx.kernel_tail, 1, nullptr, &global_tail, &local_size, 0, nullptr, nullptr),
        "clEnqueueNDRangeKernel(gelu_tail) failed"
    );
}

// Выделение выходного буфера на хосте перекрывается с выполнением ядра и D2H.
std::vector<float> output(n);

CheckCL(
    clEnqueueReadBuffer(ctx.queue, ctx.buf_out, CL_FALSE, 0, bytes, ctx.pinned_out_ptr, 0, nullptr, nullptr),
    "clEnqueueReadBuffer failed"
);

CheckCL(clFinish(ctx.queue), "clFinish failed");

std::memcpy(output.data(), ctx.pinned_out_ptr, bytes);
return output;
}
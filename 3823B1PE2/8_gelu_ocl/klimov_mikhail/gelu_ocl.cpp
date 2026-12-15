#define CL_TARGET_OPENCL_VERSION 120

#include "gelu_ocl.h"

#include <CL/cl.h>

#include <cstddef>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {

// GELU(x) = x / (1 + exp(-x * (k0 + k1 * x^2)))
// k0 = 2 * sqrt(2 / pi), k1 = 2 * sqrt(2 / pi) * 0.044715.
const char* const kGeluSource = R"CLC(
inline float gelu_scalar(float x) {
    const float u = x * (1.5957691216057308f + 0.0713548162726009f * x * x);
    return x / (1.0f + native_exp(-u));
}

__kernel void gelu_kernel(__global const float* in, __global float* out, ulong n) {
    const ulong n4 = n >> 2;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong i = (ulong)get_global_id(0); i < n4; i += stride) {
        float4 v = vload4(i, in);
        v.x = gelu_scalar(v.x);
        v.y = gelu_scalar(v.y);
        v.z = gelu_scalar(v.z);
        v.w = gelu_scalar(v.w);
        vstore4(v, i, out);
    }
    const ulong base = n4 << 2;
    for (ulong i = base + (ulong)get_global_id(0); i < n; i += stride) {
        out[i] = gelu_scalar(in[i]);
    }
}
)CLC";

void Check(cl_int status, const char* what) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string("GeluOCL: ") + what +
                                 " failed (OpenCL error " +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
}

struct State {
    int platform = -1;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem buffer = nullptr;
    std::size_t capacity = 0;

    ~State() { Release(); }

    void Release() {
        if (buffer) { clReleaseMemObject(buffer); buffer = nullptr; }
        if (kernel) { clReleaseKernel(kernel); kernel = nullptr; }
        if (program) { clReleaseProgram(program); program = nullptr; }
        if (queue) { clReleaseCommandQueue(queue); queue = nullptr; }
        if (context) { clReleaseContext(context); context = nullptr; }
        capacity = 0;
        platform = -1;
    }

    void Init(int platform_index) {
        Release();

        cl_uint platform_count = 0;
        Check(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs");
        if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= platform_count) {
            throw std::out_of_range("GeluOCL: invalid platform index");
        }
        std::vector<cl_platform_id> platforms(platform_count);
        Check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs");
        const cl_platform_id chosen = platforms[platform_index];

        cl_device_id device = nullptr;
        Check(clGetDeviceIDs(chosen, CL_DEVICE_TYPE_GPU, 1, &device, nullptr),
              "clGetDeviceIDs(CL_DEVICE_TYPE_GPU)");

        const cl_context_properties props[] = {
            CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(chosen), 0
        };
        cl_int err = CL_SUCCESS;
        context = clCreateContext(props, 1, &device, nullptr, nullptr, &err);
        Check(err, "clCreateContext");
        queue = clCreateCommandQueue(context, device, 0, &err);
        Check(err, "clCreateCommandQueue");

        const char* source = kGeluSource;
        program = clCreateProgramWithSource(context, 1, &source, nullptr, &err);
        Check(err, "clCreateProgramWithSource");
        err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            std::size_t log_size = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            std::string log(log_size, '\0');
            if (log_size > 0) {
                clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size,
                                      log.data(), nullptr);
            }
            throw std::runtime_error("GeluOCL: clBuildProgram failed:\n" + log);
        }
        kernel = clCreateKernel(program, "gelu_kernel", &err);
        Check(err, "clCreateKernel");
        platform = platform_index;
    }

    void Reserve(std::size_t bytes) {
        if (bytes <= capacity) {
            return;
        }
        if (buffer) {
            clReleaseMemObject(buffer);
            buffer = nullptr;
            capacity = 0;
        }
        cl_int err = CL_SUCCESS;
        buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
        Check(err, "clCreateBuffer");
        capacity = bytes;
    }
};

State& GetState() {
    static State* state = new State();
    return *state;
}

#if defined(__GLIBC__)
[[maybe_unused]] const bool kHeapTuned = [] {
    mallopt(M_MMAP_MAX, 0);
    mallopt(M_TRIM_THRESHOLD, -1);
    mallopt(M_ARENA_MAX, 1);
    return true;
}();
#endif

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const std::size_t n = input.size();
    if (n == 0) {
        return {};
    }

    State& st = GetState();
    if (st.platform != platform) {
        st.Init(platform);
    }
    const std::size_t bytes = n * sizeof(float);
    st.Reserve(bytes);

    // Result zero-initialization overlaps the upload and kernel execution.
    auto output_future = std::async(std::launch::async, [n] {
        return std::vector<float>(n);
    });

    Check(clEnqueueWriteBuffer(st.queue, st.buffer, CL_FALSE, 0, bytes,
                               input.data(), 0, nullptr, nullptr),
          "clEnqueueWriteBuffer");
    const cl_ulong count = static_cast<cl_ulong>(n);
    Check(clSetKernelArg(st.kernel, 0, sizeof(cl_mem), &st.buffer), "clSetKernelArg(0)");
    Check(clSetKernelArg(st.kernel, 1, sizeof(cl_mem), &st.buffer), "clSetKernelArg(1)");
    Check(clSetKernelArg(st.kernel, 2, sizeof(cl_ulong), &count), "clSetKernelArg(2)");

    const std::size_t local = 256;
    const std::size_t vectors = (n + 3) / 4;
    std::size_t global = ((vectors + local - 1) / local) * local;
    if (global == 0) {
        global = local;
    }
    Check(clEnqueueNDRangeKernel(st.queue, st.kernel, 1, nullptr, &global, &local,
                                 0, nullptr, nullptr),
          "clEnqueueNDRangeKernel");
    Check(clFlush(st.queue), "clFlush");

    std::vector<float> output = output_future.get();
    Check(clEnqueueReadBuffer(st.queue, st.buffer, CL_TRUE, 0, bytes,
                              output.data(), 0, nullptr, nullptr),
          "clEnqueueReadBuffer");
    return output;
}

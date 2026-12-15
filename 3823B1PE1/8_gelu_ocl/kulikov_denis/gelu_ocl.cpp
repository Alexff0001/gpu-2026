#include "gelu_ocl.h"

#include <CL/cl.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

const char* GELU_CL_SRC = R"OPENCL(
#define SQRT_2_OVER_PI 0.7978845608028654f
#define GELU_ALPHA     0.044715f

__kernel void apply_gelu(__global const float* in,
                         __global float* out,
                         const int total)
{
    const int idx = get_global_id(0);
    if (idx >= total) return;

    const float x  = in[idx];
    const float x3 = x * x * x;
    const float z  = SQRT_2_OVER_PI * (x + GELU_ALPHA * x3);
    const float e  = exp(2.0f * z);
    const float th = 1.0f - 2.0f / (e + 1.0f);
    out[idx] = 0.5f * x * (1.0f + th);
}
)OPENCL";

struct OclRuntime {
    cl_platform_id plat_id   = nullptr;
    cl_device_id   dev_id    = nullptr;
    cl_context     ocl_ctx   = nullptr;
    cl_command_queue ocl_queue = nullptr;
    cl_program     ocl_prog  = nullptr;
    cl_kernel      ocl_kern  = nullptr;
    cl_mem         buf_in    = nullptr;
    cl_mem         buf_out   = nullptr;
    std::size_t    buf_cap   = 0;

    void bootstrap(int platform_index) {
        cl_uint num_plat = 0;
        if (clGetPlatformIDs(0, nullptr, &num_plat) != CL_SUCCESS || num_plat == 0)
            throw std::runtime_error("OpenCL: no platforms found");
        if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= num_plat)
            throw std::runtime_error("OpenCL: platform index out of range");

        cl_platform_id plats[16];
        const cl_uint grab = num_plat < 16 ? num_plat : 16;
        if (clGetPlatformIDs(grab, plats, nullptr) != CL_SUCCESS)
            throw std::runtime_error("OpenCL: clGetPlatformIDs failed");
        plat_id = plats[platform_index];

        cl_int rc = CL_SUCCESS;
        if (clGetDeviceIDs(plat_id, CL_DEVICE_TYPE_GPU, 1, &dev_id, nullptr) != CL_SUCCESS)
            throw std::runtime_error("OpenCL: no GPU device on platform");

        ocl_ctx = clCreateContext(nullptr, 1, &dev_id, nullptr, nullptr, &rc);
        if (rc != CL_SUCCESS) throw std::runtime_error("OpenCL: clCreateContext failed");

        ocl_queue = clCreateCommandQueue(ocl_ctx, dev_id, 0, &rc);
        if (rc != CL_SUCCESS) throw std::runtime_error("OpenCL: clCreateCommandQueue failed");

        const std::size_t src_len = std::char_traits<char>::length(GELU_CL_SRC);
        ocl_prog = clCreateProgramWithSource(ocl_ctx, 1, &GELU_CL_SRC, &src_len, &rc);
        if (rc != CL_SUCCESS) throw std::runtime_error("OpenCL: clCreateProgramWithSource failed");

        if (clBuildProgram(ocl_prog, 1, &dev_id, "-cl-fast-relaxed-math", nullptr, nullptr) != CL_SUCCESS) {
            std::size_t log_len = 0;
            clGetProgramBuildInfo(ocl_prog, dev_id, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_len);
            std::string build_log(log_len, '\0');
            clGetProgramBuildInfo(ocl_prog, dev_id, CL_PROGRAM_BUILD_LOG, log_len, &build_log[0], nullptr);
            throw std::runtime_error("OpenCL build failed: " + build_log);
        }

        ocl_kern = clCreateKernel(ocl_prog, "apply_gelu", &rc);
        if (rc != CL_SUCCESS) throw std::runtime_error("OpenCL: clCreateKernel failed");
    }

    void grow_buffers(std::size_t n) {
        if (n <= buf_cap) return;
        cl_int rc = CL_SUCCESS;
        if (buf_in)  { clReleaseMemObject(buf_in);  buf_in  = nullptr; }
        if (buf_out) { clReleaseMemObject(buf_out); buf_out = nullptr; }

        buf_in = clCreateBuffer(ocl_ctx, CL_MEM_READ_ONLY,  n * sizeof(float), nullptr, &rc);
        if (rc != CL_SUCCESS) throw std::runtime_error("OpenCL: alloc input buffer failed");
        buf_out = clCreateBuffer(ocl_ctx, CL_MEM_WRITE_ONLY, n * sizeof(float), nullptr, &rc);
        if (rc != CL_SUCCESS) throw std::runtime_error("OpenCL: alloc output buffer failed");
        buf_cap = n;
    }

    ~OclRuntime() {
        if (buf_in)  clReleaseMemObject(buf_in);
        if (buf_out) clReleaseMemObject(buf_out);
        if (ocl_kern)  clReleaseKernel(ocl_kern);
        if (ocl_prog)  clReleaseProgram(ocl_prog);
        if (ocl_queue) clReleaseCommandQueue(ocl_queue);
        if (ocl_ctx)   clReleaseContext(ocl_ctx);
    }
};

OclRuntime& runtime_for(int platform) {
    static int last_platform = -1;
    static OclRuntime rt;
    if (last_platform != platform) {
        rt = OclRuntime{};
        rt.bootstrap(platform);
        last_platform = platform;
    }
    return rt;
}

void assert_ok(cl_int rc, const char* stage) {
    if (rc != CL_SUCCESS)
        throw std::runtime_error(std::string("OpenCL [") + stage + "] error "
                                 + std::to_string(rc));
}

} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    const std::size_t n = input.size();
    if (n == 0) return {};

    OclRuntime& rt = runtime_for(platform);
    rt.grow_buffers(n);

    const std::size_t bytes = n * sizeof(float);

    std::vector<float> output;
    std::thread host_alloc([&output, n]() {
        output.resize(n);
    });

    cl_event ev_write = nullptr;
    assert_ok(clEnqueueWriteBuffer(rt.ocl_queue, rt.buf_in, CL_FALSE, 0,
                                   bytes, input.data(), 0, nullptr, &ev_write),
              "write");

    assert_ok(clSetKernelArg(rt.ocl_kern, 0, sizeof(cl_mem), &rt.buf_in),  "arg0");
    assert_ok(clSetKernelArg(rt.ocl_kern, 1, sizeof(cl_mem), &rt.buf_out), "arg1");
    const int n_int = static_cast<int>(n);
    assert_ok(clSetKernelArg(rt.ocl_kern, 2, sizeof(int), &n_int),         "arg2");

    const std::size_t local  = 256;
    const std::size_t global = ((n + local - 1) / local) * local;

    cl_event ev_kernel = nullptr;
    assert_ok(clEnqueueNDRangeKernel(rt.ocl_queue, rt.ocl_kern, 1, nullptr,
                                     &global, &local, 1, &ev_write, &ev_kernel),
              "ndrange");

    host_alloc.join();

    assert_ok(clEnqueueReadBuffer(rt.ocl_queue, rt.buf_out, CL_TRUE, 0,
                                  bytes, output.data(), 1, &ev_kernel, nullptr),
              "read");

    clReleaseEvent(ev_write);
    clReleaseEvent(ev_kernel);

    return output;
}

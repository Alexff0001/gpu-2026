#include "gelu_ocl.h"

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif

#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#define CL_CHECK(call)                                                     \
  do {                                                                     \
    cl_int err_ = (call);                                                  \
    if (err_ != CL_SUCCESS) {                                              \
      std::fprintf(stderr, "OpenCL error %d at %s:%d\n",                   \
                   static_cast<int>(err_), __FILE__, __LINE__);            \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

namespace {

// GELU(x) = x / (1 + exp(-2u)), 2u = x * (2*sqrt(2/pi) + 2*sqrt(2/pi)*0.044715 * x^2)
// Каждый work-item обрабатывает 4 элемента (vload4/vstore4).
const char* kKernelSource = R"CLC(
__kernel void gelu(__global const float* restrict in,
                   __global float* restrict out,
                   const ulong n) {
    const ulong i = (ulong)get_global_id(0) * 4;
    if (i + 3 < n) {
        const float4 x = vload4(0, in + i);
        const float4 u2 = x * (1.5957691216057308f + 0.0713548162726009f * x * x);
        vstore4(x / (1.0f + exp(-u2)), 0, out + i);
    } else {
        // хвост, если n не делится на 4
        for (ulong k = i; k < n; ++k) {
            const float x = in[k];
            const float u2 = x * (1.5957691216057308f + 0.0713548162726009f * x * x);
            out[k] = x / (1.0f + exp(-u2));
        }
    }
}
)CLC";

constexpr size_t kLocal = 256;

// Ресурсы живут между вызовами: создаются при первом (прогревочном) вызове.
struct State {
  int platform = -1;
  cl_context ctx = nullptr;
  cl_device_id device = nullptr;
  cl_command_queue queue = nullptr;
  cl_program program = nullptr;
  cl_kernel kernel = nullptr;

  size_t cap = 0;
  cl_mem d_in = nullptr, d_out = nullptr;

  void Release() {
    ReleaseBuffers();
    if (kernel) clReleaseKernel(kernel);
    if (program) clReleaseProgram(program);
    if (queue) clReleaseCommandQueue(queue);
    if (ctx) clReleaseContext(ctx);
    *this = State();
  }

  void ReleaseBuffers() {
    if (d_in) clReleaseMemObject(d_in);
    if (d_out) clReleaseMemObject(d_out);
    d_in = d_out = nullptr;
    cap = 0;
  }

  void Init(int platform_index) {
    if (ctx && platform == platform_index) return;
    if (ctx) Release();

    cl_uint count = 0;
    CL_CHECK(clGetPlatformIDs(0, nullptr, &count));
    if (platform_index < 0 || static_cast<cl_uint>(platform_index) >= count) {
      std::fprintf(stderr, "OpenCL: platform %d not found (%u available)\n", platform_index, count);
      std::abort();
    }
    std::vector<cl_platform_id> platforms(count);
    CL_CHECK(clGetPlatformIDs(count, platforms.data(), nullptr));
    CL_CHECK(clGetDeviceIDs(platforms[platform_index], CL_DEVICE_TYPE_GPU, 1, &device, nullptr));

    cl_int err = CL_SUCCESS;
    ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    CL_CHECK(err);
    queue = clCreateCommandQueue(ctx, device, 0, &err);
    CL_CHECK(err);

    program = clCreateProgramWithSource(ctx, 1, &kKernelSource, nullptr, &err);
    CL_CHECK(err);
    err = clBuildProgram(program, 1, &device, "-cl-mad-enable", nullptr, nullptr);
    if (err != CL_SUCCESS) {
      size_t log_size = 0;
      clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
      std::string log(log_size, '\0');
      clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, &log[0], nullptr);
      std::fprintf(stderr, "OpenCL build failed:\n%s\n", log.c_str());
      std::abort();
    }
    kernel = clCreateKernel(program, "gelu", &err);
    CL_CHECK(err);
    platform = platform_index;
  }

  void Ensure(size_t n) {
    if (n <= cap) return;
    ReleaseBuffers();
    const size_t bytes = n * sizeof(float);
    cl_int err = CL_SUCCESS;
    d_in = clCreateBuffer(ctx, CL_MEM_READ_ONLY, bytes, nullptr, &err);
    CL_CHECK(err);
    d_out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, nullptr, &err);
    CL_CHECK(err);
    cap = n;
  }
};

State& GetState() {
  static State* s = new State();  // намеренно не удаляется: драйвер освободит при выходе
  return *s;
}

#if defined(__GLIBC__)
// Не отдавать большие блоки системе после free: со второго вызова выходной
// вектор ложится на уже отображённые страницы без page fault.
[[maybe_unused]] const bool kHeapTuned = [] {
  mallopt(M_MMAP_MAX, 0);
  mallopt(M_TRIM_THRESHOLD, -1);
  return true;
}();
#endif

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
  const size_t n = input.size();
  if (n == 0) return {};
  const size_t bytes = n * sizeof(float);

  State& st = GetState();
  st.Init(platform);
  st.Ensure(n);

  // Передача входа и счёт идут в отдельном потоке: запись из обычной памяти
  // может занимать вызывающий поток, даже если она неблокирующая.
  std::thread feeder([&] {
    const cl_ulong count = n;
    const size_t global = ((n + 3) / 4 + kLocal - 1) / kLocal * kLocal;
    CL_CHECK(clEnqueueWriteBuffer(st.queue, st.d_in, CL_FALSE, 0, bytes, input.data(), 0, nullptr, nullptr));
    CL_CHECK(clSetKernelArg(st.kernel, 0, sizeof(cl_mem), &st.d_in));
    CL_CHECK(clSetKernelArg(st.kernel, 1, sizeof(cl_mem), &st.d_out));
    CL_CHECK(clSetKernelArg(st.kernel, 2, sizeof(cl_ulong), &count));
    CL_CHECK(clEnqueueNDRangeKernel(st.queue, st.kernel, 1, nullptr, &global, &kLocal, 0, nullptr, nullptr));
    CL_CHECK(clFlush(st.queue));
  });

  // Тем временем выделяем выходной вектор.
  std::vector<float> output(n);
  feeder.join();

  // Очередь упорядоченная: чтение дождётся ядра и вернётся с готовым результатом.
  CL_CHECK(clEnqueueReadBuffer(st.queue, st.d_out, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr));
  return output;
}

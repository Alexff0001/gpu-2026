#include "gelu_ocl.h"

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
inline float4 gelu4(float4 x) {
    const float4 u2 = x * (1.5957691216057308f + 0.0713548162726009f * x * x);
    return x / (1.0f + exp(-u2));
}

__kernel void gelu(__global const float* restrict in,
                   __global float* restrict out,
                   const ulong offset,
                   const uint len) {
    const uint i = (uint)get_global_id(0) * 4u;
    if (i + 3u < len) {
        vstore4(gelu4(vload4(0, in + offset + i)), 0, out + offset + i);
    } else {
        for (uint k = i; k < len; ++k) {
            const float x = in[offset + k];
            const float u2 = x * (1.5957691216057308f + 0.0713548162726009f * x * x);
            out[offset + k] = x / (1.0f + exp(-u2));
        }
    }
}
)CLC";

constexpr size_t kChunk = size_t{1} << 22;  // 4M элементов = 16 МБ на кусок
constexpr int kQueues = 2;
constexpr size_t kLocal = 256;
constexpr size_t kDrainers = 3;  // потоков, копирующих результат в выходной вектор

struct State {
  int platform = -1;
  cl_context ctx = nullptr;
  cl_device_id device = nullptr;
  cl_command_queue queues[kQueues] = {};
  cl_program program = nullptr;
  cl_kernel kernel = nullptr;

  size_t cap = 0;
  cl_mem d_in = nullptr, d_out = nullptr;
  cl_mem pin_in = nullptr, pin_out = nullptr;  // буферы с CL_MEM_ALLOC_HOST_PTR
  float* h_in = nullptr;                       // их отображение в память хоста
  float* h_out = nullptr;

  void Release() {
    ReleaseBuffers();
    if (kernel) clReleaseKernel(kernel);
    if (program) clReleaseProgram(program);
    for (auto& q : queues)
      if (q) clReleaseCommandQueue(q);
    if (ctx) clReleaseContext(ctx);
    *this = State();
  }

  void ReleaseBuffers() {
    if (h_in) clEnqueueUnmapMemObject(queues[0], pin_in, h_in, 0, nullptr, nullptr);
    if (h_out) clEnqueueUnmapMemObject(queues[0], pin_out, h_out, 0, nullptr, nullptr);
    if (queues[0]) clFinish(queues[0]);
    for (cl_mem m : {d_in, d_out, pin_in, pin_out})
      if (m) clReleaseMemObject(m);
    d_in = d_out = pin_in = pin_out = nullptr;
    h_in = h_out = nullptr;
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

    cl_uint devices = 0;
    CL_CHECK(clGetDeviceIDs(platforms[platform_index], CL_DEVICE_TYPE_GPU, 0, nullptr, &devices));
    std::vector<cl_device_id> ids(devices);
    CL_CHECK(clGetDeviceIDs(platforms[platform_index], CL_DEVICE_TYPE_GPU, devices, ids.data(), nullptr));
    device = ids[0];

    cl_int err = CL_SUCCESS;
    ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    CL_CHECK(err);
    for (auto& q : queues) {
      q = clCreateCommandQueue(ctx, device, 0, &err);
      CL_CHECK(err);
    }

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
    // ALLOC_HOST_PTR + map = page-locked память: копирование идёт DMA без
    // промежуточного буфера драйвера и может перекрываться со счётом.
    pin_in = clCreateBuffer(ctx, CL_MEM_ALLOC_HOST_PTR | CL_MEM_READ_ONLY, bytes, nullptr, &err);
    CL_CHECK(err);
    pin_out = clCreateBuffer(ctx, CL_MEM_ALLOC_HOST_PTR | CL_MEM_WRITE_ONLY, bytes, nullptr, &err);
    CL_CHECK(err);
    h_in = static_cast<float*>(clEnqueueMapBuffer(queues[0], pin_in, CL_TRUE, CL_MAP_WRITE, 0, bytes,
                                                  0, nullptr, nullptr, &err));
    CL_CHECK(err);
    h_out = static_cast<float*>(clEnqueueMapBuffer(queues[0], pin_out, CL_TRUE, CL_MAP_READ, 0, bytes,
                                                   0, nullptr, nullptr, &err));
    CL_CHECK(err);
    cap = n;
  }
};

State& GetState() {
  static State* s = new State();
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

  State& st = GetState();
  st.Init(platform);
  st.Ensure(n);
  const size_t chunks = (n + kChunk - 1) / kChunk;
  std::vector<cl_event> done(chunks, nullptr);
  std::atomic<size_t> issued{0};

  // Поток-подавальщик: вход -> pinned -> GPU -> pinned, кусками по двум очередям.
  std::thread feeder([&] {
    for (size_t i = 0; i < chunks; ++i) {
      const size_t off = i * kChunk;
      const size_t len = n - off < kChunk ? n - off : kChunk;
      const size_t bytes = len * sizeof(float);
      cl_command_queue q = st.queues[i % kQueues];
      std::memcpy(st.h_in + off, input.data() + off, bytes);
      CL_CHECK(clEnqueueWriteBuffer(q, st.d_in, CL_FALSE, off * sizeof(float), bytes,
                                    st.h_in + off, 0, nullptr, nullptr));
      const cl_ulong offset = off;
      const cl_uint count = static_cast<cl_uint>(len);
      CL_CHECK(clSetKernelArg(st.kernel, 0, sizeof(cl_mem), &st.d_in));
      CL_CHECK(clSetKernelArg(st.kernel, 1, sizeof(cl_mem), &st.d_out));
      CL_CHECK(clSetKernelArg(st.kernel, 2, sizeof(cl_ulong), &offset));
      CL_CHECK(clSetKernelArg(st.kernel, 3, sizeof(cl_uint), &count));
      const size_t items = (len + 3) / 4;
      const size_t global = (items + kLocal - 1) / kLocal * kLocal;
      CL_CHECK(clEnqueueNDRangeKernel(q, st.kernel, 1, nullptr, &global, &kLocal, 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(q, st.d_out, CL_FALSE, off * sizeof(float), bytes,
                                   st.h_out + off, 0, nullptr, &done[i]));
      CL_CHECK(clFlush(q));
      issued.store(i + 1, std::memory_order_release);
    }
  });

  // Тем временем выделяем выходной вектор, а потом несколько потоков забирают
  // готовые куски из pinned-буфера (кусок i достаётся потоку i % kDrainers).
  std::vector<float> output(n);
  auto drain = [&](size_t first) {
    for (size_t i = first; i < chunks; i += kDrainers) {
      while (issued.load(std::memory_order_acquire) <= i) std::this_thread::yield();
      CL_CHECK(clWaitForEvents(1, &done[i]));
      clReleaseEvent(done[i]);
      const size_t off = i * kChunk;
      const size_t len = n - off < kChunk ? n - off : kChunk;
      std::memcpy(output.data() + off, st.h_out + off, len * sizeof(float));
    }
  };
  std::thread helpers[kDrainers - 1];
  for (size_t t = 1; t < kDrainers; ++t) helpers[t - 1] = std::thread(drain, t);
  drain(0);
  for (auto& h : helpers) h.join();
  feeder.join();
  return output;
}

#include "softmax_cuda.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#define CUDA_CHECK(call)                                                   \
  do {                                                                     \
    cudaError_t err_ = (call);                                             \
    if (err_ != cudaSuccess) {                                             \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
                   cudaGetErrorString(err_), __FILE__, __LINE__);          \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

namespace {

constexpr size_t kChunkElems = size_t{1} << 22;  // ~16 МБ на кусок конвейера
constexpr int kStreams = 3;
constexpr size_t kDrainers = 3;  // потоков, копирующих результат в выходной вектор
constexpr int kMaxThreads = 512;
constexpr int kVec = 8;  // float4 на поток в регистрах -> строка до 512*8*4 = 16384

__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Редукция по блоку: внутри варпа shuffle, между варпами через shared memory.
__device__ __forceinline__ float BlockMax(float v, float* sh) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = WarpMax(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  const int warps = (blockDim.x + 31) >> 5;
  v = threadIdx.x < warps ? sh[threadIdx.x] : -INFINITY;
  if (warp == 0) v = WarpMax(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  v = sh[0];
  __syncthreads();  // sh снова можно переиспользовать
  return v;
}

__device__ __forceinline__ float BlockSum(float v, float* sh) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = WarpSum(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  const int warps = (blockDim.x + 31) >> 5;
  v = threadIdx.x < warps ? sh[threadIdx.x] : 0.0f;
  if (warp == 0) v = WarpSum(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  v = sh[0];
  __syncthreads();
  return v;
}

// Основной вариант: один блок = одна строка, строка целиком в регистрах.
// Глобальная память читается один раз и пишется один раз.
__global__ __launch_bounds__(kMaxThreads) void SoftmaxCached(
    const float* __restrict__ in, float* __restrict__ out, int row4) {
  __shared__ float sh[32];
  const float4* src = reinterpret_cast<const float4*>(in) + static_cast<size_t>(blockIdx.x) * row4;
  float4* dst = reinterpret_cast<float4*>(out) + static_cast<size_t>(blockIdx.x) * row4;

  float4 v[kVec];
  float m = -INFINITY;
#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    const int idx = threadIdx.x + j * blockDim.x;
    if (idx < row4) {
      v[j] = __ldg(src + idx);
      m = fmaxf(m, fmaxf(fmaxf(v[j].x, v[j].y), fmaxf(v[j].z, v[j].w)));
    }
  }
  m = BlockMax(m, sh);

  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    const int idx = threadIdx.x + j * blockDim.x;
    if (idx < row4) {
      v[j].x = __expf(v[j].x - m);
      v[j].y = __expf(v[j].y - m);
      v[j].z = __expf(v[j].z - m);
      v[j].w = __expf(v[j].w - m);
      s += (v[j].x + v[j].y) + (v[j].z + v[j].w);
    }
  }
  const float inv = 1.0f / BlockSum(s, sh);

#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    const int idx = threadIdx.x + j * blockDim.x;
    if (idx < row4) dst[idx] = make_float4(v[j].x * inv, v[j].y * inv, v[j].z * inv, v[j].w * inv);
  }
}

// Запасной вариант для любых размеров строки: online softmax.
// Каждый поток держит пару (max, sum) и пересчитывает sum при росте max,
// потом пары сводятся по блоку, затем второй проход пишет результат.
__global__ void SoftmaxGeneric(const float* __restrict__ in, float* __restrict__ out, int row_size) {
  __shared__ float sh[32];
  const float* src = in + static_cast<size_t>(blockIdx.x) * row_size;
  float* dst = out + static_cast<size_t>(blockIdx.x) * row_size;

  float m = -INFINITY, s = 0.0f;
  for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
    const float x = src[i];
    if (x > m) {
      s = s * __expf(m - x) + 1.0f;
      m = x;
    } else {
      s += __expf(x - m);
    }
  }
  const float row_max = BlockMax(m, sh);
  const float part = (s > 0.0f) ? s * __expf(m - row_max) : 0.0f;
  const float inv = 1.0f / BlockSum(part, sh);
  for (int i = threadIdx.x; i < row_size; i += blockDim.x) dst[i] = __expf(src[i] - row_max) * inv;
}

void LaunchRows(const float* in, float* out, int rows, int row_size, cudaStream_t s) {
  if (row_size % 4 == 0 && row_size / 4 <= kMaxThreads * kVec) {
    const int row4 = row_size / 4;
    int threads = (row4 + kVec - 1) / kVec;
    threads = (threads + 31) / 32 * 32;
    if (threads > kMaxThreads) threads = kMaxThreads;
    SoftmaxCached<<<rows, threads, 0, s>>>(in, out, row4);
  } else {
    int threads = (row_size + 31) / 32 * 32;
    if (threads > kMaxThreads) threads = kMaxThreads;
    SoftmaxGeneric<<<rows, threads, 0, s>>>(in, out, row_size);
  }
  CUDA_CHECK(cudaGetLastError());
}

struct State {
  size_t cap = 0;
  float* d_in = nullptr;
  float* d_out = nullptr;
  float* h_in = nullptr;   // pinned
  float* h_out = nullptr;  // pinned
  cudaStream_t streams[kStreams] = {};
  std::vector<cudaEvent_t> done;
  bool init = false;

  void Ensure(size_t n, size_t chunks) {
    if (!init) {
      for (auto& s : streams) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
      init = true;
    }
    if (n > cap) {
      if (cap) {
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFreeHost(h_in));
        CUDA_CHECK(cudaFreeHost(h_out));
      }
      CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
      CUDA_CHECK(cudaMallocHost(&h_in, n * sizeof(float)));
      CUDA_CHECK(cudaMallocHost(&h_out, n * sizeof(float)));
      cap = n;
    }
    while (done.size() < chunks) {
      cudaEvent_t e;
      CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      done.push_back(e);
    }
  }
};

State& GetState() {
  static State* s = new State();
  return *s;
}

#if defined(__GLIBC__)
[[maybe_unused]] const bool kHeapTuned = [] {
  mallopt(M_MMAP_MAX, 0);
  mallopt(M_TRIM_THRESHOLD, -1);
  return true;
}();
#endif

}  // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
  const size_t n = input.size();
  if (n == 0 || row_count <= 0) return std::vector<float>(n);
  const int row_size = static_cast<int>(n / row_count);

  // Конвейер по кускам из целых строк (~16 МБ).
  size_t chunk_rows = kChunkElems / row_size;
  if (chunk_rows < 1) chunk_rows = 1;
  if (chunk_rows > static_cast<size_t>(row_count)) chunk_rows = row_count;
  const size_t chunks = (row_count + chunk_rows - 1) / chunk_rows;

  State& st = GetState();
  st.Ensure(n, chunks);
  std::atomic<size_t> issued{0};

  std::thread feeder([&] {
    for (size_t i = 0; i < chunks; ++i) {
      const size_t row0 = i * chunk_rows;
      const size_t rows = row_count - row0 < chunk_rows ? row_count - row0 : chunk_rows;
      const size_t off = row0 * row_size;
      const size_t bytes = rows * row_size * sizeof(float);
      cudaStream_t s = st.streams[i % kStreams];
      std::memcpy(st.h_in + off, input.data() + off, bytes);
      CUDA_CHECK(cudaMemcpyAsync(st.d_in + off, st.h_in + off, bytes, cudaMemcpyHostToDevice, s));
      LaunchRows(st.d_in + off, st.d_out + off, static_cast<int>(rows), row_size, s);
      CUDA_CHECK(cudaMemcpyAsync(st.h_out + off, st.d_out + off, bytes, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaEventRecord(st.done[i], s));
      issued.store(i + 1, std::memory_order_release);
    }
  });

  // Выделение и обнуление выходного вектора идут параллельно с GPU, потом
  // несколько потоков забирают готовые куски (кусок i - потоку i % kDrainers).
  std::vector<float> output(n);
  auto drain = [&](size_t first) {
    for (size_t i = first; i < chunks; i += kDrainers) {
      while (issued.load(std::memory_order_acquire) <= i) std::this_thread::yield();
      CUDA_CHECK(cudaEventSynchronize(st.done[i]));
      const size_t row0 = i * chunk_rows;
      const size_t rows = row_count - row0 < chunk_rows ? row_count - row0 : chunk_rows;
      const size_t off = row0 * row_size;
      std::memcpy(output.data() + off, st.h_out + off, rows * row_size * sizeof(float));
    }
  };
  std::thread helpers[kDrainers - 1];
  for (size_t t = 1; t < kDrainers; ++t) helpers[t - 1] = std::thread(drain, t);
  drain(0);
  for (auto& h : helpers) h.join();
  feeder.join();
  return output;
}

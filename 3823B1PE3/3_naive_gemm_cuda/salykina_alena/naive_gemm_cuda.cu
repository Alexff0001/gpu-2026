#include "naive_gemm_cuda.h"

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

// Наивное умножение: без shared memory, каждый поток читает A и B прямо из
// глобальной памяти. Чтобы чтения были дружественными к варпу:
//  * поток считает плитку TM x 4 элементов C (4 соседних столбца = один float4);
//  * 32 потока варпа берут соседние float4 из строки B -> одна 512-байтная
//    coalesced-транзакция; строку A варп читает одним и тем же адресом (broadcast);
//  * по k идём шагом 4 и читаем A тоже float4.
constexpr int kTM = 8;               // строк C на поток
constexpr int kBX = 32;              // потоков по столбцам (один варп)
constexpr int kBY = 8;               // потоков по строкам
constexpr int kTileCols = kBX * 4;   // 128 столбцов C на блок
constexpr int kTileRows = kBY * kTM; // 64 строки C на блок
constexpr int kStreams = 2;
constexpr size_t kBPieces = 8;  // на сколько кусков резать передачу B

__global__ __launch_bounds__(kBX * kBY) void NaiveGemmTiled(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int n) {
  const int col = (blockIdx.x * kBX + threadIdx.x) * 4;
  const int row = (blockIdx.y * kBY + threadIdx.y) * kTM;

  float acc[kTM][4] = {};
  const float* a_row = a + static_cast<size_t>(row) * n;

  for (int k = 0; k < n; k += 4) {
    float4 bv[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      bv[kk] = __ldg(reinterpret_cast<const float4*>(b + static_cast<size_t>(k + kk) * n + col));
#pragma unroll
    for (int r = 0; r < kTM; ++r) {
      const float4 av = __ldg(reinterpret_cast<const float4*>(a_row + static_cast<size_t>(r) * n + k));
      const float as[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        acc[r][0] = fmaf(as[kk], bv[kk].x, acc[r][0]);
        acc[r][1] = fmaf(as[kk], bv[kk].y, acc[r][1]);
        acc[r][2] = fmaf(as[kk], bv[kk].z, acc[r][2]);
        acc[r][3] = fmaf(as[kk], bv[kk].w, acc[r][3]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kTM; ++r)
    *reinterpret_cast<float4*>(c + static_cast<size_t>(row + r) * n + col) =
        make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
}

// Для маленьких матриц (n < 128): один поток - один элемент C.
__global__ void NaiveGemmSimple(const float* __restrict__ a, const float* __restrict__ b,
                                float* __restrict__ c, int n, int rows) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= rows || col >= n) return;
  float sum = 0.0f;
  for (int k = 0; k < n; ++k) sum = fmaf(a[static_cast<size_t>(row) * n + k], b[static_cast<size_t>(k) * n + col], sum);
  c[static_cast<size_t>(row) * n + col] = sum;
}

void LaunchRows(const float* a, const float* b, float* c, int n, int rows, cudaStream_t s) {
  if (n % kTileCols == 0 && rows % kTileRows == 0) {
    const dim3 block(kBX, kBY);
    const dim3 grid(n / kTileCols, rows / kTileRows);
    NaiveGemmTiled<<<grid, block, 0, s>>>(a, b, c, n);
  } else {
    const dim3 block(16, 16);
    const dim3 grid((n + 15) / 16, (rows + 15) / 16);
    NaiveGemmSimple<<<grid, block, 0, s>>>(a, b, c, n, rows);
  }
  CUDA_CHECK(cudaGetLastError());
}

struct State {
  size_t cap = 0;
  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  float *h_a = nullptr, *h_b = nullptr, *h_c = nullptr;  // pinned
  cudaStream_t streams[kStreams] = {};
  cudaEvent_t b_ready = nullptr;
  std::vector<cudaEvent_t> done;

  void Ensure(size_t elems, int chunks) {
    if (!b_ready) {
      for (auto& s : streams) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
      CUDA_CHECK(cudaEventCreateWithFlags(&b_ready, cudaEventDisableTiming));
    }
    if (elems > cap) {
      if (cap) {
        for (float* p : {d_a, d_b, d_c}) CUDA_CHECK(cudaFree(p));
        for (float* p : {h_a, h_b, h_c}) CUDA_CHECK(cudaFreeHost(p));
      }
      const size_t bytes = elems * sizeof(float);
      CUDA_CHECK(cudaMalloc(&d_a, bytes));
      CUDA_CHECK(cudaMalloc(&d_b, bytes));
      CUDA_CHECK(cudaMalloc(&d_c, bytes));
      CUDA_CHECK(cudaMallocHost(&h_a, bytes));
      CUDA_CHECK(cudaMallocHost(&h_b, bytes));
      CUDA_CHECK(cudaMallocHost(&h_c, bytes));
      cap = elems;
    }
    while (done.size() < static_cast<size_t>(chunks)) {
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

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
  if (n <= 0) return {};
  const size_t nn = static_cast<size_t>(n) * n;

  // Строки C делим на куски: пока считается кусок i, едет A для i+1 и C для i-1.
  int chunks = n / kTileRows;
  if (chunks > 8) chunks = 8;
  if (chunks < 1 || n % kTileCols != 0) chunks = 1;
  const int rows = n / chunks;

  State& st = GetState();
  st.Ensure(nn, chunks);
  std::atomic<int> issued{0};

  std::thread feeder([&] {
    // B нужна целиком до начала счёта: шлём её кусками, чтобы DMA шёл,
    // пока процессор копирует следующий кусок в pinned-буфер.
    const size_t piece = (nn + kBPieces - 1) / kBPieces;
    for (size_t off = 0; off < nn; off += piece) {
      const size_t len = nn - off < piece ? nn - off : piece;
      std::memcpy(st.h_b + off, b.data() + off, len * sizeof(float));
      CUDA_CHECK(cudaMemcpyAsync(st.d_b + off, st.h_b + off, len * sizeof(float),
                                 cudaMemcpyHostToDevice, st.streams[0]));
    }
    CUDA_CHECK(cudaEventRecord(st.b_ready, st.streams[0]));
    for (int i = 0; i < chunks; ++i) {
      cudaStream_t s = st.streams[i % kStreams];
      const size_t off = static_cast<size_t>(i) * rows * n;
      const size_t bytes = static_cast<size_t>(rows) * n * sizeof(float);
      std::memcpy(st.h_a + off, a.data() + off, bytes);
      CUDA_CHECK(cudaMemcpyAsync(st.d_a + off, st.h_a + off, bytes, cudaMemcpyHostToDevice, s));
      if (i % kStreams != 0) CUDA_CHECK(cudaStreamWaitEvent(s, st.b_ready, 0));
      LaunchRows(st.d_a + off, st.d_b, st.d_c + off, n, rows, s);
      CUDA_CHECK(cudaMemcpyAsync(st.h_c + off, st.d_c + off, bytes, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaEventRecord(st.done[i], s));
      issued.store(i + 1, std::memory_order_release);
    }
  });

  std::vector<float> c(nn);  // выделение и обнуление идут параллельно с GPU
  for (int i = 0; i < chunks; ++i) {
    while (issued.load(std::memory_order_acquire) <= i) std::this_thread::yield();
    CUDA_CHECK(cudaEventSynchronize(st.done[i]));
    const size_t off = static_cast<size_t>(i) * rows * n;
    std::memcpy(c.data() + off, st.h_c + off, static_cast<size_t>(rows) * n * sizeof(float));
  }
  feeder.join();
  return c;
}

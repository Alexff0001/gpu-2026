#include "gemm_cublas.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <cublas_v2.h>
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

#define CUBLAS_CHECK(call)                                                 \
  do {                                                                     \
    cublasStatus_t st_ = (call);                                           \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                    \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n",                   \
                   static_cast<int>(st_), __FILE__, __LINE__);             \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

namespace {

constexpr int kStreams = 2;
constexpr size_t kBPieces = 8;  // на сколько кусков резать передачу B

struct State {
  size_t cap = 0;
  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  float *h_a = nullptr, *h_b = nullptr, *h_c = nullptr;  // pinned
  cudaStream_t streams[kStreams] = {};
  cudaEvent_t b_ready = nullptr;
  std::vector<cudaEvent_t> done;
  // Свой хэндл на каждый stream: у хэндла общий workspace, и чередовать на нём
  // stream'ы, которые работают одновременно, небезопасно.
  cublasHandle_t handles[kStreams] = {};

  void Ensure(size_t elems, int chunks) {
    if (!b_ready) {
      for (int i = 0; i < kStreams; ++i) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasCreate(&handles[i]));
        CUBLAS_CHECK(cublasSetStream(handles[i], streams[i]));
        // Обычная FP32-математика (без TF32): точность как у эталона на CPU.
        CUBLAS_CHECK(cublasSetMathMode(handles[i], CUBLAS_DEFAULT_MATH));
      }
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

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
  if (n <= 0) return {};
  const size_t nn = static_cast<size_t>(n) * n;

  // Куски по строкам C: передачи A и C идут параллельно со счётом.
  int chunks = n / 128;
  if (chunks > 8) chunks = 8;
  if (chunks < 1) chunks = 1;
  const int rows = n / chunks;

  State& st = GetState();
  st.Ensure(nn, chunks);
  std::atomic<int> issued{0};

  std::thread feeder([&] {
    const float alpha = 1.0f, beta = 0.0f;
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
      // Матрицы хранятся по строкам, cuBLAS читает по столбцам: буфер X по строкам
      // для него выглядит как X^T. Поэтому C^T = B^T * A^T, т.е. sgemm(B, A),
      // и транспонировать ничего не нужно. Кусок строк A/C = кусок столбцов A^T/C^T.
      CUBLAS_CHECK(cublasSgemm(st.handles[i % kStreams], CUBLAS_OP_N, CUBLAS_OP_N,
                               n, rows, n,
                               &alpha,
                               st.d_b, n,
                               st.d_a + off, n,
                               &beta,
                               st.d_c + off, n));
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

#include "block_gemm_cuda.h"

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

// Блочное умножение с shared memory.
// Один блок CUDA считает блок C размером BM x BN. Для каждого блока по k:
//   1) грузим блок A (BM x BK) и блок B (BK x BN) в shared memory;
//   2) __syncthreads();
//   3) каждый поток умножает свою плитку TM x TN, накапливая в регистрах;
//   4) __syncthreads();
// В конце плитки C пишутся в глобальную память float4.
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int kThreads = (BM / TM) * (BN / TN);  // 256
constexpr int kStreams = 2;
constexpr size_t kBPieces = 8;  // на сколько кусков резать передачу B

static_assert(BM * BK == kThreads * 4, "каждый поток грузит один float4 из A");
static_assert(BK * BN == kThreads * 4, "каждый поток грузит один float4 из B");

__global__ __launch_bounds__(kThreads) void BlockGemm(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int n) {
  // A хранится транспонированным (As[k][m]), чтобы читать столбец плитки как float4.
  __shared__ __align__(16) float as[2][BK * BM];
  __shared__ __align__(16) float bs[2][BK * BN];

  const int tid = threadIdx.x;
  const int thread_col = tid % (BN / TN);
  const int thread_row = tid / (BN / TN);

  a += static_cast<size_t>(blockIdx.y) * BM * n;
  b += static_cast<size_t>(blockIdx.x) * BN;
  c += static_cast<size_t>(blockIdx.y) * BM * n + static_cast<size_t>(blockIdx.x) * BN;

  // кто какой float4 грузит
  const int a_row = tid / (BK / 4);       // 0..127
  const int a_col = (tid % (BK / 4)) * 4; // 0 или 4
  const int b_row = tid / (BN / 4);       // 0..7
  const int b_col = (tid % (BN / 4)) * 4; // 0..124

  float acc[TM][TN] = {};
  float reg_m[TM];
  float reg_n[TN];

  // Двойная буферизация: пока считаем плитку из буфера cur, следующая уже
  // загружена в регистры и после синхронизации кладётся в другой буфер.
  float4 next_a = __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(a_row) * n + a_col));
  float4 next_b = __ldg(reinterpret_cast<const float4*>(b + static_cast<size_t>(b_row) * n + b_col));
  int cur = 0;
  as[cur][(a_col + 0) * BM + a_row] = next_a.x;
  as[cur][(a_col + 1) * BM + a_row] = next_a.y;
  as[cur][(a_col + 2) * BM + a_row] = next_a.z;
  as[cur][(a_col + 3) * BM + a_row] = next_a.w;
  *reinterpret_cast<float4*>(&bs[cur][b_row * BN + b_col]) = next_b;
  __syncthreads();

  for (int k0 = 0; k0 < n; k0 += BK) {
    const bool has_next = k0 + BK < n;
    if (has_next) {
      next_a = __ldg(reinterpret_cast<const float4*>(a + static_cast<size_t>(a_row) * n + k0 + BK + a_col));
      next_b = __ldg(reinterpret_cast<const float4*>(b + static_cast<size_t>(k0 + BK + b_row) * n + b_col));
    }

#pragma unroll
    for (int k = 0; k < BK; ++k) {
      const float4 m0 = *reinterpret_cast<const float4*>(&as[cur][k * BM + thread_row * TM]);
      const float4 m1 = *reinterpret_cast<const float4*>(&as[cur][k * BM + thread_row * TM + 4]);
      const float4 n0 = *reinterpret_cast<const float4*>(&bs[cur][k * BN + thread_col * TN]);
      const float4 n1 = *reinterpret_cast<const float4*>(&bs[cur][k * BN + thread_col * TN + 4]);
      reg_m[0] = m0.x; reg_m[1] = m0.y; reg_m[2] = m0.z; reg_m[3] = m0.w;
      reg_m[4] = m1.x; reg_m[5] = m1.y; reg_m[6] = m1.z; reg_m[7] = m1.w;
      reg_n[0] = n0.x; reg_n[1] = n0.y; reg_n[2] = n0.z; reg_n[3] = n0.w;
      reg_n[4] = n1.x; reg_n[5] = n1.y; reg_n[6] = n1.z; reg_n[7] = n1.w;
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(reg_m[i], reg_n[j], acc[i][j]);
    }

    if (has_next) {
      const int nxt = cur ^ 1;
      as[nxt][(a_col + 0) * BM + a_row] = next_a.x;
      as[nxt][(a_col + 1) * BM + a_row] = next_a.y;
      as[nxt][(a_col + 2) * BM + a_row] = next_a.z;
      as[nxt][(a_col + 3) * BM + a_row] = next_a.w;
      *reinterpret_cast<float4*>(&bs[nxt][b_row * BN + b_col]) = next_b;
      __syncthreads();
      cur = nxt;
    }
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    float* dst = c + static_cast<size_t>(thread_row * TM + i) * n + thread_col * TN;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
  }
}

// Для маленьких матриц (n < 128): классический блочный вариант 16x16,
// один поток - один элемент C, с проверкой границ.
constexpr int kSmallTile = 16;

__global__ void BlockGemmSmall(const float* __restrict__ a, const float* __restrict__ b,
                               float* __restrict__ c, int n, int rows) {
  __shared__ float as[kSmallTile][kSmallTile];
  __shared__ float bs[kSmallTile][kSmallTile];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * kSmallTile + ty;
  const int col = blockIdx.x * kSmallTile + tx;
  float sum = 0.0f;
  for (int k0 = 0; k0 < n; k0 += kSmallTile) {
    as[ty][tx] = (row < rows && k0 + tx < n) ? a[static_cast<size_t>(row) * n + k0 + tx] : 0.0f;
    bs[ty][tx] = (k0 + ty < n && col < n) ? b[static_cast<size_t>(k0 + ty) * n + col] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kSmallTile; ++k) sum = fmaf(as[ty][k], bs[k][tx], sum);
    __syncthreads();
  }
  if (row < rows && col < n) c[static_cast<size_t>(row) * n + col] = sum;
}

void LaunchRows(const float* a, const float* b, float* c, int n, int rows, cudaStream_t s) {
  if (n % BN == 0 && rows % BM == 0) {
    BlockGemm<<<dim3(n / BN, rows / BM), kThreads, 0, s>>>(a, b, c, n);
  } else {
    const dim3 block(kSmallTile, kSmallTile);
    const dim3 grid((n + kSmallTile - 1) / kSmallTile, (rows + kSmallTile - 1) / kSmallTile);
    BlockGemmSmall<<<grid, block, 0, s>>>(a, b, c, n, rows);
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

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
  if (n <= 0) return {};
  const size_t nn = static_cast<size_t>(n) * n;

  // Строки C делим на куски, чтобы передачи A и C шли параллельно со счётом.
  int chunks = n / BM;
  if (chunks > 8) chunks = 8;
  if (chunks < 1 || n % BN != 0) chunks = 1;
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

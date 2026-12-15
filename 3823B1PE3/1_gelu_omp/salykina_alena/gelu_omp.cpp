#include "gelu_omp.h"

#include <cstdint>
#include <cstring>

#include <omp.h>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

// GELU(x) = 0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))
// Так как 0.5(1 + tanh(u)) = 1 / (1 + exp(-2u)), то
// GELU(x) = x / (1 + exp(-2u)),  где 2u = x * (1.5957691 + 0.0713548 * x^2).
// Одна экспонента и одно деление вместо tanh.

namespace {

constexpr float kC1 = 1.5957691216057308f;  // 2 * sqrt(2 / pi)
constexpr float kC2 = 0.0713548162726009f;  // 2 * sqrt(2 / pi) * 0.044715

// Ограничение x диапазоном [lo, hi] без сравнений float.
// Биты float, переведённые в «ключ» b ^ ((b >> 31) & 0x7fffffff), упорядочены так
// же, как сами числа, поэтому сравнивать можно целые. Сравнения float при
// стандартном -ftrapping-math мешают GCC векторизовать цикл, целые - нет.
inline int32_t FloatKey(float x) {
  int32_t b;
  std::memcpy(&b, &x, sizeof(b));
  return b ^ ((b >> 31) & 0x7fffffff);
}

inline float KeyFloat(int32_t k) {
  const int32_t b = k ^ ((k >> 31) & 0x7fffffff);
  float x;
  std::memcpy(&x, &b, sizeof(x));
  return x;
}

inline float Clamp(float x, float lo, float hi) {
  int32_t k = FloatKey(x);
  const int32_t klo = FloatKey(lo), khi = FloatKey(hi);
  k = k < klo ? klo : k;
  k = k > khi ? khi : k;
  return KeyFloat(k);
}

// expf без ветвлений (Cephes): x = k*ln2 + f, exp(x) = 2^k * P(f).
// Векторизуется компилятором, точность ~1-2 ulp.
inline float FastExp(float x) {
  x = Clamp(x, -87.3f, 88.0f);
  // k = round(x / ln2); x/ln2 в [-126, 127], поэтому +128.5 даёт положительное
  // число и усечение к нулю работает как floor
  const int k = static_cast<int>(x * 1.44269504088896341f + 128.5f) - 128;
  const float kf = static_cast<float>(k);
  float f = x - kf * 0.693359375f;  // ln2 = hi + lo (Cody-Waite)
  f = f + kf * 2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * f + 1.3981999507e-3f;
  p = p * f + 8.3334519073e-3f;
  p = p * f + 4.1665795894e-2f;
  p = p * f + 1.6666665459e-1f;
  p = p * f + 5.0000001201e-1f;
  const float e = p * f * f + f + 1.0f;
  const int32_t bits = (k + 127) << 23;  // 2^k
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  return e * scale;
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
// GCC соберёт две версии (AVX2 и обычную SSE2) и при запуске выберет по
// наличию AVX2 у процессора. ("arch=haswell" не годится: он проверяет модель
// процессора, а не набор инструкций, и на других CPU выбирает обычную версию.)
__attribute__((target_clones("avx2", "default")))
#endif
void GeluRange(const float* __restrict in, float* __restrict out, int64_t n) {
#pragma omp simd
  for (int64_t i = 0; i < n; ++i) {
    const float x = in[i];
    out[i] = x / (1.0f + FastExp(-x * (kC1 + kC2 * x * x)));
  }
}

#if defined(__GLIBC__)
// Большие блоки glibc выдаёт через mmap и возвращает системе на free, поэтому
// каждый вызов заново ловит ~130 тыс. page fault на 512 МБ выходного вектора.
// Оставляем память в куче процесса: со второго вызова страницы уже готовы.
[[maybe_unused]] const bool kHeapTuned = [] {
  mallopt(M_MMAP_MAX, 0);
  mallopt(M_TRIM_THRESHOLD, -1);
  return true;
}();
#endif

}  // namespace

std::vector<float> GeluOMP(const std::vector<float>& input) {
  const int64_t n = static_cast<int64_t>(input.size());
  std::vector<float> output(input.size());
  const float* in = input.data();
  float* out = output.data();

#pragma omp parallel
  {
    // Каждый поток берёт свой непрерывный кусок, выровненный на 16 элементов (64 байта)
    const int64_t threads = omp_get_num_threads();
    const int64_t tid = omp_get_thread_num();
    const int64_t per = ((n + threads - 1) / threads + 15) & ~int64_t{15};
    const int64_t begin = tid * per < n ? tid * per : n;
    const int64_t end = begin + per < n ? begin + per : n;
    if (end > begin) GeluRange(in + begin, out + begin, end - begin);
  }
  return output;
}

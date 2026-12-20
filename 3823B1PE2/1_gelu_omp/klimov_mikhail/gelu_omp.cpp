#include "gelu_omp.h"

#include <omp.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

// GELU(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
// 0.5 * (1 + tanh(u)) = 1 / (1 + exp(-2u)), so
// GELU(x) = x / (1 + exp(-x * (k0 + k1 * x^2))),
// where k0 = 2 * sqrt(2 / pi), k1 = k0 * 0.044715.

namespace {

constexpr float kK0 = 1.5957691216057308f;
constexpr float kK1 = 0.0713548162726009f;
constexpr float kLog2E = 1.44269504088896341f;

// Maps a float to an int32 preserving order, so clamping can be done with
// integer min/max and the loop vectorizes without trapping-math flags.
inline int32_t ToKey(float x) {
    int32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits ^ ((bits >> 31) & 0x7fffffff);
}

inline float FromKey(int32_t key) {
    const int32_t bits = key ^ ((key >> 31) & 0x7fffffff);
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

inline float Clamp(float x, float lo, float hi) {
    int32_t key = ToKey(x);
    const int32_t klo = ToKey(lo);
    const int32_t khi = ToKey(hi);
    key = key < klo ? klo : key;
    key = key > khi ? khi : key;
    return FromKey(key);
}

// Branchless expf (Cephes-style): x = n * ln2 + r, exp(x) = 2^n * P(r).
inline float FastExp(float x) {
    x = Clamp(x, -87.3f, 88.0f);
    const int32_t n = static_cast<int32_t>(x * kLog2E + 128.5f) - 128;
    const float fn = static_cast<float>(n);
    const float r = (x - fn * 0.693359375f) + fn * 2.12194440e-4f;

    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    const float e = p * r * r + r + 1.0f;

    const int32_t bits = (n + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return e * scale;
}

inline float Gelu(float x) {
    const float arg = -x * (kK0 + kK1 * x * x);
    return x / (1.0f + FastExp(arg));
}

#if defined(__GNUC__) && !defined(__clang__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target_clones("avx2,fma", "default")))
#endif
void GeluRange(const float* __restrict__ in, float* __restrict__ out, std::size_t n) {
#pragma omp simd
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = Gelu(in[i]);
    }
}

#if defined(__GLIBC__)
// Keep large allocations on the heap instead of mmap: glibc would return
// every 512 MB block to the OS and page-fault again on each call.
[[maybe_unused]] const bool kHeapTuned = [] {
    mallopt(M_MMAP_MAX, 0);
    mallopt(M_TRIM_THRESHOLD, -1);
    return true;
}();
#endif

}  // namespace

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const std::size_t n = input.size();
    std::vector<float> output(n);
    if (n == 0) {
        return output;
    }

    const float* in = input.data();
    float* out = output.data();

#pragma omp parallel
    {
        const std::size_t threads = static_cast<std::size_t>(omp_get_num_threads());
        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
        const std::size_t per = ((n + threads - 1) / threads + 15) & ~std::size_t{15};
        const std::size_t begin = tid * per < n ? tid * per : n;
        const std::size_t end = begin + per < n ? begin + per : n;
        if (end > begin) {
            GeluRange(in + begin, out + begin, end - begin);
        }
    }
    return output;
}

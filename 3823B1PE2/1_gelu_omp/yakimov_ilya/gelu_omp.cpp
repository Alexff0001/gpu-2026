#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-trapping-math")
#endif

#include "gelu_omp.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define GELU_TARGET_CLONES __attribute__((target_clones("arch=haswell", "default")))
#else
#define GELU_TARGET_CLONES
#endif

#if defined(__GNUC__)
#define GELU_INLINE inline __attribute__((always_inline))
#else
#define GELU_INLINE inline
#endif

static GELU_INLINE float FastExp(float x) {
    x = x < -87.0f ? -87.0f : x;
    x = x > 88.0f ? 88.0f : x;
    const float t = x * 1.44269504088896341f;
    const std::int32_t m = static_cast<std::int32_t>(t + 128.5f);
    const float f = t - static_cast<float>(m - 128);
    float p = 1.5403530e-4f;
    p = p * f + 1.3333558e-3f;
    p = p * f + 9.6181291e-3f;
    p = p * f + 5.5504109e-2f;
    p = p * f + 2.4022651e-1f;
    p = p * f + 6.9314718e-1f;
    p = p * f + 1.0f;
    const std::int32_t bits = (m - 1) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

GELU_TARGET_CLONES
static void GeluChunk(const float* __restrict in, float* __restrict out, std::ptrdiff_t count) {
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
#pragma omp simd
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const float x = in[i];
        const float u = k0 * (x + k1 * x * x * x);
        out[i] = x / (1.0f + FastExp(-2.0f * u));
    }
}

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(input.size());
    std::vector<float> output(input.size());
    if (n == 0) return output;

    const float* in = input.data();
    float* out = output.data();

    const std::ptrdiff_t kChunk = 4096;
    const std::ptrdiff_t chunks = (n + kChunk - 1) / kChunk;

#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t c = 0; c < chunks; ++c) {
        const std::ptrdiff_t begin = c * kChunk;
        const std::ptrdiff_t len = (n - begin < kChunk) ? (n - begin) : kChunk;
        GeluChunk(in + begin, out + begin, len);
    }
    return output;
}

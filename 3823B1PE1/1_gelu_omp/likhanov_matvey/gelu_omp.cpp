#include "gelu_omp.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <omp.h>

namespace {

constexpr float kC0 = 1.5957691216057308f;
constexpr float kC1 = kC0 * 0.044715f;

inline float FastExp(float a) {
    const float t = a * 1.4426950408889634f;
    const std::int32_t n = static_cast<std::int32_t>(t + (t >= 0.0f ? 0.5f : -0.5f));
    const float nf = static_cast<float>(n);
    const float r = (a - nf * 0.693359375f) + nf * 2.12194440e-4f;

    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    const float exp_r = p * r * r + r + 1.0f;

    const std::int32_t bits = (127 + n) << 23;
    float pow2;
    std::memcpy(&pow2, &bits, sizeof(pow2));
    return exp_r * pow2;
}

inline float Gelu(float x) {
    const float u = x * (kC0 + kC1 * x * x);
    float a = -u;
    a = a > 87.0f ? 87.0f : a;
    a = a < -87.0f ? -87.0f : a;
    return x / (1.0f + FastExp(a));
}

}  // namespace

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const std::size_t n = input.size();
    std::vector<float> output(n);
    const float* in = input.data();
    float* out = output.data();

#pragma omp parallel for simd schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = Gelu(in[i]);
    }

    return output;
}

#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

namespace {

// GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// Equivalently: x / (1 + exp2(-kA * x - kB * x^3)), where
// kA = 2 * sqrt(2/pi) / ln(2), kB = kA * 0.044715.
constexpr float kA = 2.302208198144325f;
constexpr float kB = 0.1029432395800235f;

__attribute__((target("avx2,fma")))
void GeluKernel(const float* __restrict__ in, float* __restrict__ out, std::ptrdiff_t n) {
#pragma omp parallel for simd schedule(static)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        const float x = in[i];
        const float t = x * (kA + kB * x * x);
        out[i] = x / (1.0f + exp2f(-t));
    }
}

}  // namespace

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const std::size_t n = input.size();
    std::vector<float> output(n);
    if (n == 0) {
        return output;
    }
    GeluKernel(input.data(), output.data(), static_cast<std::ptrdiff_t>(n));
    return output;
}

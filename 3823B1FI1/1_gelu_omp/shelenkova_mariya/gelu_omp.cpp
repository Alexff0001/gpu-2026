#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const std::size_t n = input.size();
    std::vector<float> result(n);

    const float* in = input.data();
    float* out = result.data();
    
    const float k0 = -2.0f * 0.7978845608028654f;
    const float k1 = k0 * 0.044715f;

    const long long size = static_cast<long long>(n);

#pragma omp parallel for simd schedule(static)
    for (long long i = 0; i < size; ++i) {
        const float x = in[i];
        const float x2 = x * x;
        // -2z = x * (k0 + k1 * x^2)
        const float t = x * (k0 + k1 * x2);
        out[i] = x / (1.0f + std::exp(t));
    }

    return result;
}

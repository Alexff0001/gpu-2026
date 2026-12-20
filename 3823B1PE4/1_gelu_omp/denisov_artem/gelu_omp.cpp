#include "gelu_omp.h"

#include <cmath>
#include <omp.h>

// GELU(x) = 0.5x(1 + tanh(z)), z = sqrt(2/pi)(x + 0.044715x^3)
// Since 0.5(1 + tanh(z)) = 1 / (1 + exp(-2z)):
//     GELU(x) = x / (1 + exp(-2z))
std::vector<float> GeluOMP(const std::vector<float>& input) {
    const long long n = static_cast<long long>(input.size());
    std::vector<float> output(input.size());

    const float* __restrict in = input.data();
    float* __restrict out = output.data();

    constexpr float c = 0.7978845608028654f;  // sqrt(2/pi)
    constexpr float k0 = -2.0f * c;
    constexpr float k1 = -2.0f * c * 0.044715f;

#pragma omp parallel for simd schedule(static)
    for (long long i = 0; i < n; ++i) {
        const float x = in[i];
        const float t = x * (k0 + k1 * x * x);  // -2z
        out[i] = x / (1.0f + std::exp(t));
    }

    return output;
}

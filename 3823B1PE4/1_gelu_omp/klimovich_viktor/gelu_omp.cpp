#include "gelu_omp.h"

#include <cmath>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    constexpr float kA = -2.0f * 0.7978845608028654f;
    constexpr float kB = kA * 0.044715f;

    const int size = static_cast<int>(input.size());
    std::vector<float> output(size);

    const float* in = input.data();
    float* out = output.data();

    #pragma omp parallel for simd schedule(static)
    for (int i = 0; i < size; ++i) {
        const float x = in[i];
        out[i] = x / (1.0f + std::exp(x * (kA + kB * x * x)));
    }

    return output;
}

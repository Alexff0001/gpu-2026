
#include "gelu_omp.h"
#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const std::size_t n = input.size();
    std::vector<float> result(n);

    constexpr float k = 0.7978845608f;

    #pragma omp parallel for simd schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        const float x = input[i];
        const float p = k * (x + 0.044715f * x * x * x);

        result[i] = x / (1.0f + std::exp(-2.0f * p));
    }

    return result;
}

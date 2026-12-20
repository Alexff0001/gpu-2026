#include "gelu_omp.h"

#include <cmath>
#include <cstddef>
#include <vector>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> result(input.size());

    constexpr float CF = 0.044715f;
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;

    const std::size_t n = input.size();

    #pragma omp parallel for simd schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        const float x = input[i];
        const float x3 = x * x * x;

        const float z = SQRT_2_OVER_PI * (x + CF * x3);

        result[i] = x / (1.0f + std::exp(-2.0f * z));
    }

    return result;
}
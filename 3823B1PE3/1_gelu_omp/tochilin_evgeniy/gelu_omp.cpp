#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> result(input.size());
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(input.size());
    constexpr float scale = 1.5957691216057307f; // 2 * sqrt(2 / pi)
    constexpr float cubic = 0.044715f;

#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const float x = input[i];
        const float argument = scale * x * (1.0f + cubic * x * x);
        // 0.5 * (1 + tanh(t)) = 1 / (1 + exp(-2 * t)).
        result[i] = x / (1.0f + std::exp(-argument));
    }

    return result;
}

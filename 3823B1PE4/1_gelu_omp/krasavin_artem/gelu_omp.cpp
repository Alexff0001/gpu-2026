#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    constexpr float scale = 1.5957691216057308f;  // 2 * sqrt(2 / pi)
    constexpr float cubic = 0.044715f;
    const std::size_t count = input.size();
    std::vector<float> output(count);

    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < count; ++i) {
        const float x = input[i];
        const float z = scale * (x + cubic * x * x * x);

        // Evaluate x * sigmoid(z) without a positive exponential argument.
        const float e = std::exp(-std::abs(z));
        const float numerator = z < 0.0f ? x * e : x;
        output[i] = numerator / (1.0f + e);
    }

    return output;
}

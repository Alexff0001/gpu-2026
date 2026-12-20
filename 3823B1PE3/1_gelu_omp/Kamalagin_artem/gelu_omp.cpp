#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> result(input.size());
    const auto count = static_cast<std::ptrdiff_t>(input.size());

    #pragma omp parallel for schedule(static) if(count >= 4096)
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const float x = input[i];
        // 0.5 * (1 + tanh(t)) is the sigmoid of 2*t.
        const float t = 1.59576912f * x * (1.0f + 0.044715f * x * x);
        result[i] = x / (1.0f + std::exp(-t));
    }
    return result;
}

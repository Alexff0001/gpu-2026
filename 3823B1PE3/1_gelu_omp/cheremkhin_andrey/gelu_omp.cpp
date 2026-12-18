#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> result(input.size());
    const auto n = static_cast<std::ptrdiff_t>(input.size());
    constexpr float scale = 0.7978845608f;  // sqrt(2 / pi)

    #pragma omp parallel for schedule(static) if(n >= 4096)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        const float x = input[i];
        const float arg = scale * x * (1.0f + 0.044715f * x * x);
        result[i] = 0.5f * x * (1.0f + std::tanh(arg));
    }
    return result;
}

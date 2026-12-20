#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    constexpr float scale = 0.7978845608028654f;
    constexpr float cubic = 0.044715f;
    const auto count = static_cast<std::ptrdiff_t>(input.size());
    std::vector<float> result(input.size());

    #pragma omp parallel for schedule(static) if(count >= 16384)
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const float x = input[i];
        const float z = scale * x * (1.0f + cubic * x * x);
        result[i] = 0.5f * x * (1.0f + std::tanh(z));
    }
    return result;
}

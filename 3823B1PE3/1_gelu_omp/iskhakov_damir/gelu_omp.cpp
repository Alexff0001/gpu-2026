#include "gelu_omp.h"
#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const std::size_t elementCount = input.size();
    std::vector<float> result(elementCount);

    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    constexpr float kCubicCoeff    = 0.044715f;

    #pragma omp parallel for
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(elementCount); ++i) {
        const float value = input[i];

        const float tanhArgument = kSqrtTwoOverPi * (value + kCubicCoeff * value * value * value);

        result[i] = value / (1.0f + std::expf(-2.0f * tanhArgument));
    }
    return result;
}

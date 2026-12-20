#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

namespace {

inline float GeluElement(float value) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    constexpr float kCubicCoefficient = 0.044715f;

    const float transformed =
        kSqrtTwoOverPi * (value + kCubicCoefficient * value * value * value);

    return value / (1.0f + std::exp(-2.0f * transformed));
}

} // namespace

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> output(input.size());

    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(input.size());

    #pragma omp parallel for simd schedule(static)
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        output[i] = GeluElement(input[i]);
    }

    return output;
}

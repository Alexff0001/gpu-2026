#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> output(input.size());

    constexpr float kSqrtTwoOverPi = 0.7978845608f;
    constexpr float kCubicCoefficient = 0.044715f;

    const std::ptrdiff_t n =
        static_cast<std::ptrdiff_t>(input.size());

    #pragma omp parallel for simd schedule(static) if (n >= 4096)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        const float x = input[static_cast<std::size_t>(i)];

        const float x3 = x * x * x;

        const float z = kSqrtTwoOverPi *
                (x + kCubicCoefficient * x3);

        output[static_cast<std::size_t>(i)] =
            x / (1.0f + std::exp(-2.0f * z));
    }

    return output;
}
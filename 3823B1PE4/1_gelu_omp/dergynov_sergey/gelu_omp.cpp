#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> output(input.size());

    constexpr float sqrt_two_over_pi = 0.7978845608f;

    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0;
         i < static_cast<std::ptrdiff_t>(input.size()); ++i) {
        const float x = input[i];
        const float t = sqrt_two_over_pi *
                        (x + 0.044715f * x * x * x);

        const float e = std::exp(-2.0f * std::abs(t));
        output[i] = (t >= 0.0f)
            ? x / (1.0f + e)
            : x * e / (1.0f + e);
    }

    return output;
}
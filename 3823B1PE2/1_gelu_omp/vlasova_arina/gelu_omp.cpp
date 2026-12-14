
#include "gelu_omp.h"

#include <cmath>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> output(input.size());

    constexpr float coefficient = 0.79788456f;
    constexpr float cubic_coefficient = 0.044715f;

    #pragma omp parallel for simd schedule(static)
    for (long long i = 0; i < static_cast<long long>(input.size()); ++i) {
        const float x = input[i];
        const float x3 = x * x * x;

        const float z = coefficient * (x + cubic_coefficient * x3);

        output[i] = x / (1.0f + std::exp(-2.0f * z));
    }

    return output;
}

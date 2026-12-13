#include "gelu_omp.h"
#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float> &input) {
    std::vector<float> output(input.size());
    const auto size = static_cast<std::ptrdiff_t>(input.size());
// 0.5 * (1 + tanh(z)) = 1 / (1 + exp(-2*z)).
#pragma omp parallel for simd schedule(static) if (size >= 4096)
    for (std::ptrdiff_t i = 0; i < size; ++i) {
        const float x = input[i];
        output[i] = x / (1.0f + std::exp(-1.5957691216f * x * (1.0f + 0.044715f * x * x)));
    }
    return output;
}

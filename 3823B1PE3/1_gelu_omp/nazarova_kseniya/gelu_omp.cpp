#include "gelu_omp.h"
#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input)
{
    std::vector<float> output(input.size());
    const auto length = static_cast<std::ptrdiff_t>(input.size());

    // (1 + tanh(z)) / 2 equals sigmoid(2z).
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < length; ++i) {
        const float x = input[i];
        const float z = 1.5957691216f * x * (1.f + 0.044715f * x * x);
        output[i] = x / (1.f + std::exp(-z));
    }
    return output;
}

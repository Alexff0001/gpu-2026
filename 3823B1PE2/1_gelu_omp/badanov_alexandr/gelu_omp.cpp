#include "gelu_omp.h"
#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {

    std::vector<float> output(input.size());

    constexpr float k = 0.7978845608028654f;
    constexpr float c = 0.044715f;
    
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(input.size());
    
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const float x = input[static_cast<std::size_t>(i)];
        const float x3 = x * x * x;
        output[static_cast<std::size_t>(i)] = 0.5f * x * (1.0f + std::tanh(k * (x + c * x3)));
    }

    return output;

}

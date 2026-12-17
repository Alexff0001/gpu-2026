#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    constexpr float linear = 1.5957691216f;
    constexpr float cubic = linear * 0.044715f;
    const auto count = static_cast<std::ptrdiff_t>(input.size());
    std::vector<float> output(input.size());

#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp parallel for simd schedule(static) if(count >= 16384)
#else
#pragma omp parallel for schedule(static) if(count >= 16384)
#endif
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const float x = input[i];
        const float z = x * (linear + cubic * x * x);
        const float e = std::exp(-std::abs(z));
        output[i] = x * ((x < 0.0f ? e : 1.0f) / (1.0f + e));
    }
    return output;
}

#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const std::size_t size = input.size();
    std::vector<float> result(size);

    if (size == 0) {
        return result;
    }

    const float* __restrict in_ptr = input.data();
    float* __restrict out_ptr = result.data();

    constexpr float kAlpha = -1.5957691216f;
    constexpr float kBeta = 0.044715f;

#pragma omp parallel for simd schedule(static)
    for (std::size_t i = 0; i < size; ++i) {
        const float x = in_ptr[i];
        const float x2 = x * x;
        const float arg = kAlpha * x * (1.0f + kBeta * x2);
        out_ptr[i] = x / (1.0f + std::exp(arg));
    }

    return result;
}

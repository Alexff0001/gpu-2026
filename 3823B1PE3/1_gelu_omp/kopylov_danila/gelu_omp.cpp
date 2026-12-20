#include "gelu_omp.h"

#include <cmath>
#include <cstddef>
#include <omp.h>

namespace {

constexpr float C1 = -1.5957691216057308f;
constexpr float C2 = -0.07135481627260025f;

}

std::vector<float> GeluOMP(const std::vector<float>& input) {
    if (input.empty()) {
        return {};
    }

    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(input.size());
    const float* __restrict__ in = input.data();
    std::vector<float> result(input.size());
    float* __restrict__ out = result.data();

#pragma omp parallel for simd schedule(static)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        const float x = in[i];
        out[i] = x / (1.0f + std::exp(x * (C1 + C2 * x * x)));
    }

    return result;
}

#include "gelu_omp.h"
#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> output(input.size());
    #pragma omp parallel for simd schedule(static) if(input.size() >= 32768)
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float x = input[i];
        const float z = 1.5957691216f * x * (1.0f + 0.044715f * x * x);
        const float e = std::exp(-std::abs(z));
        output[i] = x * (z >= 0.0f ? 1.0f : e) / (1.0f + e);
    }
    return output;
}

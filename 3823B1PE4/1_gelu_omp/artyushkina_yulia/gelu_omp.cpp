#include "gelu_omp.h"
#include <cmath>
#include <omp.h>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const size_t n = input.size();
    std::vector<float> output(n);

    const float kSqrt2OverPi = std::sqrt(2.0f / 3.14159265358979323846f);

    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        const float x  = input[i];
        const float x3 = x * x * x;

        const float inner = kSqrt2OverPi * (x + 0.044715f * x3);

        const float e2 = std::exp(2.0f * inner);
        const float tanh_val = (e2 - 1.0f) / (e2 + 1.0f);

        output[i] = 0.5f * x * (1.0f + tanh_val);
    }
    return output;
}
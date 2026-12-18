#include "gelu_omp.h"
#include <cmath>

const float SQRT_2_OVER_PI = 0.7978845608f;
const float GELU_COEF = 0.044715f;

std::vector<float> GeluOMP(const std::vector<float>& input) {
    int size = static_cast<int>(input.size());
    std::vector<float> output(size);

#pragma omp parallel for
    for (int i = 0; i < size; ++i) {
        float x = input[i];
        float inner = SQRT_2_OVER_PI * (x + GELU_COEF * x * x * x);
        output[i] = 0.5f * x * (1.0f + std::tanh(inner));
    }

    return output;
}

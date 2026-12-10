#include "gelu_omp.h"
#include <cmath>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> output(input.size());

    #pragma omp parallel for
    for (int i = 0; i < static_cast<int>(input.size()); ++i) {
        float x = input[i];

        float value = 0.5f * x * (
            1.0f + std::tanh(
                0.7978845608f * (x + 0.044715f * x * x * x)
            )
        );

        output[i] = value;
    }

    return output;
}
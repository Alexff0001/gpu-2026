#include "gelu_omp.h"

#include <cmath>
#include <vector>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const size_t razmer = input.size();
    std::vector<float> vyhod(razmer);

    const float sqrt2pi = 0.7978845608028654f;
    const float koeff = 0.044715f;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < razmer; ++i) {
        const float x = input[i];
        const float x3 = x * x * x;
        const float argument = sqrt2pi * (x + koeff * x3);
        const float eksponenta = std::exp(2.0f * argument);
        const float tanh_znach = 1.0f - 2.0f / (eksponenta + 1.0f);

        vyhod[i] = 0.5f * x * (1.0f + tanh_znach);
    }

    return vyhod;
}
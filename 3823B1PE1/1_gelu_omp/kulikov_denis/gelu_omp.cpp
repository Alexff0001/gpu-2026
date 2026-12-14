#include "gelu_omp.h"
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kAlpha       = 0.044715f;

    inline float fast_tanh_approx(float z) noexcept {
        const float e = std::exp(2.0f * z);
        return 1.0f - 2.0f / (e + 1.0f);
    }

    inline float compute_gelu(float x) noexcept {
        const float x_cubed = x * x * x;
        const float inner_arg = kSqrt2OverPi * (x + kAlpha * x_cubed);
        return 0.5f * x * (1.0f + fast_tanh_approx(inner_arg));
    }

} // namespace

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const size_t n = input.size();

    std::vector<float> output(n);

    const float* __restrict in_ptr  = input.data();
    float*       __restrict out_ptr = output.data();

    #pragma omp parallel for schedule(static) if(n > 1024)
    for (size_t i = 0; i < n; ++i) {
        out_ptr[i] = compute_gelu(in_ptr[i]);
    }

    return output;
}

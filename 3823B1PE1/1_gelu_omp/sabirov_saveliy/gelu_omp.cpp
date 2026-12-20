#include "gelu_omp.h"

#include <array>
#include <cmath>
#include <cstddef>
#if defined(__linux__)
#include <cstdint>
#include <sys/mman.h>
#endif

namespace {
// GELU(x) = max(x,0) - correction(|x|). Interpolate the smooth,
// symmetric correction on [0,8]; its tail is below float precision.
constexpr int scale = 1024;
constexpr int limit = 8 * scale;

const auto correction = [] {
    std::array<float, limit + 2> table{};
    for (int i = 0; i < limit; ++i) {
        const double x = double(i) / scale;
        table[i] = x / (1.0 + std::exp(1.5957691216057308 * x * (1.0 + 0.044715 * x * x)));
    }
    return table;
}();
} // namespace

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#pragma GCC target("avx2,fma")
#endif
std::vector<float> GeluOMP(const std::vector<float>& input) {
    std::vector<float> result;
    result.reserve(input.size());
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Advise only whole huge pages inside the allocation, before first touch.
    constexpr std::uintptr_t page = 2u << 20;
    const auto ptr = reinterpret_cast<std::uintptr_t>(result.data());
    const auto begin = (ptr + page - 1) & ~(page - 1);
    const auto end = (ptr + input.size() * sizeof(float)) & ~(page - 1);
    if (end > begin)
        madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
#endif
    result.resize(input.size());
#ifdef _MSC_VER
#pragma omp parallel for schedule(static) if (input.size() >= 32768)
#else
#pragma omp parallel for simd schedule(static) if (input.size() >= 32768)
#endif
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float x = input[i];
        const float scaled = std::fabs(x) * scale;
        const float pos = scaled < limit ? scaled : float(limit);
        const int j = static_cast<int>(pos);
        const float delta = correction[j + 1] - correction[j];
        result[i] = (x < 0 ? 0.0f : x) - (correction[j] + (pos - j) * delta);
    }
    return result;
}

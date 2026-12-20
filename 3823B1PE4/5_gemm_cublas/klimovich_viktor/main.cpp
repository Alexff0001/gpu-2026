#include "gemm_cublas.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::vector<float> GemmReference(const std::vector<float>& a, const std::vector<float>& b, int n) {
    std::vector<float> c(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) {
                sum += static_cast<double>(a[i * n + k]) * b[k * n + j];
            }
            c[i * n + j] = static_cast<float>(sum);
        }
    }
    return c;
}

static bool Check(const std::vector<float>& a, const std::vector<float>& b, int n) {
    const std::vector<float> result = GemmCUBLAS(a, b, n);
    const std::vector<float> expected = GemmReference(a, b, n);
    if (result.size() != expected.size()) {
        return false;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::fabs(result[i] - expected[i]) > 1e-3f + 1e-4f * std::fabs(expected[i])) {
            std::printf("n=%d mismatch at %zu: got=%g expected=%g\n", n, i, result[i], expected[i]);
            return false;
        }
    }
    return true;
}

int main() {
    std::mt19937 gen(0);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    bool ok = true;
    for (int n : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}) {
        std::vector<float> a(static_cast<size_t>(n) * n);
        std::vector<float> b(a.size());
        for (float& x : a) {
            x = dist(gen);
        }
        for (float& x : b) {
            x = dist(gen);
        }
        ok &= Check(a, b, n);

        std::vector<float> identity(a.size(), 0.0f);
        std::vector<float> zero(a.size(), 0.0f);
        for (int i = 0; i < n; ++i) {
            identity[i * n + i] = 1.0f;
        }
        ok &= (GemmCUBLAS(a, identity, n) == a);
        ok &= (GemmCUBLAS(identity, a, n) == a);
        ok &= (GemmCUBLAS(a, zero, n) == zero);
    }
    {
        const std::vector<float> a = {1, 2, 3, 4};
        const std::vector<float> b = {5, 6, 7, 8};
        ok &= (GemmCUBLAS(a, b, 2) == std::vector<float>{19, 22, 43, 50});
    }
    std::printf("correctness: %s\n", ok ? "OK" : "FAIL");

    const int n = 4096;
    std::vector<float> a(static_cast<size_t>(n) * n);
    std::vector<float> b(a.size());
    for (float& x : a) {
        x = dist(gen);
    }
    for (float& x : b) {
        x = dist(gen);
    }

    GemmCUBLAS(a, b, n);

    std::vector<double> time_list;
    for (int i = 0; i < 4; ++i) {
        const auto start = std::chrono::high_resolution_clock::now();
        const std::vector<float> result = GemmCUBLAS(a, b, n);
        const auto end = std::chrono::high_resolution_clock::now();
        time_list.push_back(std::chrono::duration<double>(end - start).count());
    }
    const double time = *std::min_element(time_list.begin(), time_list.end());
    std::printf("time: %.4f s\n", time);

    return ok ? 0 : 1;
}

#include "gelu_ocl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static float GeluReference(float x) {
    const double v = x;
    return static_cast<float>(0.5 * v * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (v + 0.044715 * v * v * v))));
}

static bool Check(const std::vector<float>& input) {
    const std::vector<float> result = GeluOCL(input, 0);
    if (result.size() != input.size()) {
        return false;
    }
    for (size_t i = 0; i < input.size(); ++i) {
        const float expected = GeluReference(input[i]);
        if (std::fabs(result[i] - expected) > 1e-5f + 1e-5f * std::fabs(expected)) {
            std::printf("mismatch at %zu: x=%g got=%g expected=%g\n", i, input[i], result[i], expected);
            return false;
        }
    }
    return true;
}

int main() {
    bool ok = true;
    ok &= Check({});
    ok &= Check({0.0f});
    ok &= Check({1.0f});
    ok &= Check({-1.0f, 0.5f, -0.5f, 3.0f, -3.0f, 10.0f, -10.0f, 50.0f, -50.0f, 100.0f, -100.0f, 1e6f, -1e6f});

    std::mt19937 gen(0);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (size_t size : {2, 7, 255, 256, 257, 1000, 1023, 100003}) {
        std::vector<float> input(size);
        for (float& x : input) {
            x = dist(gen);
        }
        ok &= Check(input);
    }
    std::printf("correctness: %s\n", ok ? "OK" : "FAIL");

    std::vector<float> input(33554432);
    for (float& x : input) {
        x = dist(gen);
    }

    GeluOCL(input, 0);

    std::vector<double> time_list;
    for (int i = 0; i < 4; ++i) {
        const auto start = std::chrono::high_resolution_clock::now();
        const std::vector<float> result = GeluOCL(input, 0);
        const auto end = std::chrono::high_resolution_clock::now();
        time_list.push_back(std::chrono::duration<double>(end - start).count());
    }
    const double time = *std::min_element(time_list.begin(), time_list.end());
    std::printf("time: %.4f s\n", time);

    return ok ? 0 : 1;
}

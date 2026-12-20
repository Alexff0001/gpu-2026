#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "gelu_ocl.h"

static float GeluRef(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

int main() {
    const size_t n = 134217728;
    std::vector<float> input(n);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (auto& v : input) v = dist(gen);

    auto output = GeluOCL(input, 0);  // warming-up

    double max_err = 0.0;
    for (size_t i = 0; i < n; i += 997)
        max_err = std::max(max_err, (double)std::fabs(output[i] - GeluRef(input[i])));

    std::vector<double> time_list;
    for (int i = 0; i < 4; ++i) {
        auto start = std::chrono::high_resolution_clock::now();
        output = GeluOCL(input, 0);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration = end - start;
        time_list.push_back(duration.count());
    }
    double time = *std::min_element(time_list.begin(), time_list.end());
    std::cout << "max error: " << max_err << "\ntime: " << time << " s" << std::endl;
}

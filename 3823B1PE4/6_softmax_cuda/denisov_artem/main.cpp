#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "softmax_cuda.h"

int main() {
    const int row_count = 4096, row_size = 8192;
    std::vector<float> input((size_t)row_count * row_size);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (auto& v : input) v = dist(gen);

    auto out = SoftmaxCUDA(input, row_count);  // warming-up

    double max_err = 0.0;
    for (int r = 0; r < row_count; r += 511) {
        const float* x = &input[(size_t)r * row_size];
        double m = *std::max_element(x, x + row_size), s = 0.0;
        for (int i = 0; i < row_size; ++i) s += std::exp(x[i] - m);
        for (int i = 0; i < row_size; ++i)
            max_err = std::max(max_err, std::fabs(std::exp(x[i] - m) / s - out[(size_t)r * row_size + i]));
    }

    std::vector<double> time_list;
    for (int i = 0; i < 4; ++i) {
        auto start = std::chrono::high_resolution_clock::now();
        out = SoftmaxCUDA(input, row_count);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration = end - start;
        time_list.push_back(duration.count());
    }
    double time = *std::min_element(time_list.begin(), time_list.end());
    std::cout << "max error: " << max_err << "\ntime: " << time << " s" << std::endl;
}

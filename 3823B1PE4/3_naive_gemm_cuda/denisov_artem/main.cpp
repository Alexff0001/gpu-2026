#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "naive_gemm_cuda.h"

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 4096;
    std::vector<float> a((size_t)n * n), b((size_t)n * n);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : a) v = dist(gen);
    for (auto& v : b) v = dist(gen);

    auto c = NaiveGemmCUDA(a, b, n);  // warming-up

    // Check a few elements against CPU reference.
    double max_err = 0.0;
    for (int t = 0; t < 64; ++t) {
        int i = gen() % n, j = gen() % n;
        double ref = 0.0;
        for (int k = 0; k < n; ++k) ref += (double)a[(size_t)i * n + k] * b[(size_t)k * n + j];
        max_err = std::max(max_err, std::fabs(ref - c[(size_t)i * n + j]));
    }

    std::vector<double> time_list;
    for (int i = 0; i < 4; ++i) {
        auto start = std::chrono::high_resolution_clock::now();
        c = NaiveGemmCUDA(a, b, n);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> duration = end - start;
        time_list.push_back(duration.count());
    }
    double time = *std::min_element(time_list.begin(), time_list.end());
    std::cout << "n = " << n << "\nmax error: " << max_err << "\ntime: " << time << " s" << std::endl;
}

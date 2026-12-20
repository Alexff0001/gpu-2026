#include "softmax_cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::vector<float> SoftmaxReference(const std::vector<float>& input, int row_count) {
    const int row_size = static_cast<int>(input.size() / row_count);
    std::vector<float> output(input.size());
    for (int r = 0; r < row_count; ++r) {
        const float* row = input.data() + static_cast<size_t>(r) * row_size;
        double max_value = row[0];
        for (int i = 1; i < row_size; ++i) {
            max_value = std::max(max_value, static_cast<double>(row[i]));
        }
        double sum = 0.0;
        for (int i = 0; i < row_size; ++i) {
            sum += std::exp(row[i] - max_value);
        }
        for (int i = 0; i < row_size; ++i) {
            output[static_cast<size_t>(r) * row_size + i] = static_cast<float>(std::exp(row[i] - max_value) / sum);
        }
    }
    return output;
}

static bool Check(const std::vector<float>& input, int row_count) {
    if (input.empty()) {
        return SoftmaxCUDA(input, row_count).empty();
    }
    const std::vector<float> result = SoftmaxCUDA(input, row_count);
    const std::vector<float> expected = SoftmaxReference(input, row_count);
    if (result.size() != expected.size()) {
        return false;
    }
    const int row_size = static_cast<int>(input.size() / row_count);
    for (int r = 0; r < row_count; ++r) {
        double sum = 0.0;
        for (int i = 0; i < row_size; ++i) {
            const size_t index = static_cast<size_t>(r) * row_size + i;
            sum += result[index];
            if (!(std::fabs(result[index] - expected[index]) <= 1e-6f + 1e-4f * std::fabs(expected[index]))) {
                std::printf("row=%d size=%d mismatch at %d: got=%g expected=%g\n", r, row_size, i, result[index], expected[index]);
                return false;
            }
        }
        if (std::fabs(sum - 1.0) > 1e-4) {
            std::printf("row=%d sum=%g\n", r, sum);
            return false;
        }
    }
    return true;
}

int main() {
    std::mt19937 gen(0);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    bool ok = true;
    ok &= Check({}, 1);
    ok &= Check({3.0f}, 1);
    ok &= Check(std::vector<float>(64, 5.0f), 4);
    ok &= Check({1000.0f, 1001.0f, 1002.0f, 1003.0f, -1000.0f, 0.0f, 1000.0f, 999.0f}, 2);

    for (int row_size : {1, 2, 4, 32, 256, 512, 1024, 4096}) {
        for (int row_count : {1, 3, 16}) {
            std::vector<float> input(static_cast<size_t>(row_size) * row_count);
            for (float& x : input) {
                x = dist(gen);
            }
            ok &= Check(input, row_count);
        }
    }
    std::printf("correctness: %s\n", ok ? "OK" : "FAIL");

    const int row_count = 8192;
    const int row_size = 4096;
    std::vector<float> input(static_cast<size_t>(row_count) * row_size);
    for (float& x : input) {
        x = dist(gen);
    }

    SoftmaxCUDA(input, row_count);

    std::vector<double> time_list;
    for (int i = 0; i < 4; ++i) {
        const auto start = std::chrono::high_resolution_clock::now();
        const std::vector<float> result = SoftmaxCUDA(input, row_count);
        const auto end = std::chrono::high_resolution_clock::now();
        time_list.push_back(std::chrono::duration<double>(end - start).count());
    }
    const double time = *std::min_element(time_list.begin(), time_list.end());
    std::printf("time: %.4f s\n", time);

    return ok ? 0 : 1;
}

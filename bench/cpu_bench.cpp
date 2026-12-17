#include "engine/cpu.h"
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 1) { std::cerr << "usage: " << argv[0] << "\n"; return 1; }
    constexpr std::size_t rows = 4096, cols = 4096, repetitions = 30;
    std::vector<float> a(rows * cols, 0.001f), x(cols, 0.25f), y(rows);
    const auto fn = engine::cpu::gemv();
    for (int i = 0; i < 3; ++i) fn(a.data(), x.data(), y.data(), rows, cols);
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < repetitions; ++i) fn(a.data(), x.data(), y.data(), rows, cols);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "backend=" << engine::cpu::backend_name() << " threads=1 rows=" << rows << " cols=" << cols
              << " repetitions=" << repetitions << " mean_ms=" << std::fixed << std::setprecision(3)
              << sec * 1000 / repetitions << " matrix_GB_per_s=" << (double(rows) * cols * sizeof(float) * repetitions / sec / 1e9)
              << " checksum=" << y[0] << "\n";
}

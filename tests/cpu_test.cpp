#include "engine/cpu.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
#ifdef ENGINE_DISABLE_SIMD
    const auto& features=engine::cpu::cpu_features();
    if(features.avx2 || features.fma || features.f16c || std::string(engine::cpu::backend_name())!="scalar")return 1;
#endif
    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> dist(-1, 1);
    for (std::size_t rows : {std::size_t(0), std::size_t(1), std::size_t(3), std::size_t(17)}) {
        for (std::size_t cols : {std::size_t(0), std::size_t(1), std::size_t(7), std::size_t(31), std::size_t(32), std::size_t(33), std::size_t(63), std::size_t(256), std::size_t(1025)}) {
            std::vector<float> a(rows * cols), x(cols), ref(rows, 42), got(rows, 42);
            for (auto& v : a) v = dist(gen);
            for (auto& v : x) v = dist(gen);
            engine::cpu::gemv_scalar(a.data(), x.data(), ref.data(), rows, cols);
            engine::cpu::gemv()(a.data(), x.data(), got.data(), rows, cols);
            for (std::size_t r = 0; r < rows; ++r) {
                double exact = 0;
                for (std::size_t c = 0; c < cols; ++c) exact += double(a[r * cols + c]) * x[c];
                const double tolerance = 1e-4 * std::max(1.0, std::abs(exact));
                if (std::abs(ref[r] - exact) > tolerance || std::abs(got[r] - exact) > tolerance) {
                    std::cerr << "gemv mismatch rows=" << rows << " cols=" << cols << " row=" << r << '\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "CPU GEMV correctness: " << engine::cpu::backend_name() << "\n";
}

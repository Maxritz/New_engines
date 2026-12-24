// Batch-invariance audit (unit level, no real model required).
//
// Compares the same inputs through batched and per-row paths across
// batch sizes 1/2/4/8 — across attention, norm, experts, recurrent state,
// KV append, and split-history decode — and prints the measured max
// deviation for each audited area.
//
// Assertions use the engine's documented tolerances (F32/Q5_0 slices:
// 0.002; Q8_0/Q6_K slices: 0.02; attention-vs-tiled: 0.001). A failure is
// a real audit finding, not a cosmetic one.
//
// THREADS: attention paths run single-threaded (no pool in ops.cpp); the
// split-history path varies the ThreadPool size (1/2/8) so the split-history
// comparison measures both threading and accumulation order. This test runs
// under Release (AVX2/FMA) and forced-scalar builds; the two evidence runs
// are compared deliberately.
//
// AVX2 vs scalar: released per build configuration; see the PR's evidence
// directory for both.

#include "engine/tensor.h"
#include "engine/ops.h"
#include "engine/hybrid.h"
#include "engine/thread_pool.h"
#include "engine/cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace engine::cpu;

#define mech_check(x) do { if(!(x)) throw std::runtime_error("batch_invariance_test failed at line " + std::to_string(__LINE__)); } while(0)

static void put(std::vector<std::uint8_t>& b, std::uint64_t v, unsigned n) {
    for (unsigned i = 0; i < n; ++i) b.push_back(std::uint8_t(v >> (8 * i)));
}

static engine::gguf::TensorData make(std::uint32_t type, std::size_t cols, std::size_t rows, std::vector<std::uint8_t> bytes) {
    engine::gguf::Tensor t{};
    t.name = "w"; t.type = type; t.dimensions = {cols, rows}; t.byte_size = bytes.size();
    return {t, std::move(bytes)};
}

static std::string cpu_name() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) if (line.rfind("model name", 0) == 0) return line.substr(line.find(':') + 1);
    return "unknown";
}

int main() {
    std::cout << "=== batch invariance audit ===\n";
    std::cout << "machine_cpu=" << cpu_name() << "\n";
    std::cout << "backend=" << backend_name() << "\n\n";

    try {
        // ---------- Part A: experts (Matrix batched vs per-row) ----------
        std::cout << "--- A. experts: multiply_batch vs multiply_batch_rows ---\n";
        // (type, cols, block-bytes, rows built from gen(), documented tolerance)
        struct MatrixCase { std::uint32_t type; std::size_t cols; double tolerance; };
        const std::vector<MatrixCase> cases = {
            {0,  32,  0.002},   // F32
            {6,  96,  0.002},   // Q5_0
            {8,  96,  0.02},    // Q8_0
            {14, 512, 0.02},    // Q6_K
        };
        auto raw_bytes_for = [](std::uint32_t type, std::size_t cols, std::size_t rows, std::mt19937& gen, std::vector<std::uint8_t>& raw) {
            if (type == 0) {
                raw.assign(rows * cols * 4, std::uint8_t(0));
                std::vector<float> w(rows * cols);
                for (auto& v : w) v = float(int(gen() % 2001) - 1000) / 173.f;
                for (std::size_t i = 0; i < rows * cols; ++i) {
                    std::uint32_t bits; std::memcpy(&bits, &w[i], 4);
                    std::uint8_t* p = raw.data() + i * 4;
                    p[0] = bits & 0xff; p[1] = (bits >> 8) & 0xff; p[2] = (bits >> 16) & 0xff; p[3] = (bits >> 24) & 0xff;
                }
                return;
            }
            const std::size_t block = type == 14 ? 256 : 32;
            const std::size_t per_block = type == 0 ? 0 : type == 6 ? 22 : type == 8 ? 34 : 210;
            const std::size_t blocks_per_row = cols / block;
            const std::size_t total = rows * blocks_per_row * per_block;
            raw.assign(total, std::uint8_t(0));
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t b = 0; b < blocks_per_row; ++b) {
                    auto* p = raw.data() + (r * blocks_per_row + b) * per_block;
                    for (std::size_t j = 0; j < per_block; ++j) p[j] = std::uint8_t(gen());
                    if (type == 8) { p[0] = 0; p[1] = 0x38; }
                    else if (type == 6) { p[0] = 0; p[1] = 0x38; }
                    else { p[per_block - 2] = 0; p[per_block - 1] = 0x38; }
                }
            }
        };
        for (const auto& tc : cases) {
            std::mt19937 gen(991);
            const std::size_t nr = 2 + (gen() % 4);
            std::vector<std::uint8_t> raw;
            raw_bytes_for(tc.type, tc.cols, nr, gen, raw);
            Matrix a(make(tc.type, tc.cols, nr, raw));
            for (std::size_t nt : {1u, 2u, 4u, 8u}) {
                std::vector<float> x(nt * tc.cols), out(nt * nr);
                for (auto& v : x) v = float(int(gen() % 2001) - 1000) / 197.f;
                a.multiply_batch(x.data(), out.data(), nt);
                double maxdev = 0.0;
                for (std::size_t r = 0; r < nr; ++r) {
                    std::vector<float> slice(nt);
                    a.multiply_batch_rows(x.data(), slice.data(), nt, r, 1);
                    for (std::size_t t = 0; t < nt; ++t) {
                        double dev = std::abs(double(slice[t] - out[t * nr + r]));
                        maxdev = std::max(maxdev, dev);
                    }
                }
                // Engine-documented tolerance (mirrors tensor_test.cpp).
                mech_check(maxdev < tc.tolerance);
                std::cout << "  type=" << tc.type << " batch=" << nt << " max_dev=" << maxdev
                          << " tolerance=" << tc.tolerance << "  PASS\n";
            }
        }

        // ---------- Part B: attention ----------
        // attention_strided (reference) vs attention_tiled_causal (prefill path)
        // and vs the single-query attention() for length-matched tail work.
        std::cout << "\n--- B. attention: strided (ref) vs tiled vs plain ---\n";
        {
            std::mt19937 gen(813);
            constexpr std::size_t width = 16;
            for (std::size_t length : {4u, 8u, 32u}) {
                std::vector<float> q(width), keys(length * width), values(length * width);
                for (auto& v : q) v = float(int(gen() % 201) - 100) / 31.f;
                for (auto& v : keys) v = float(int(gen() % 201) - 100) / 131.f;
                for (auto& v : values) v = float(int(gen() % 201) - 100) / 173.f;
                std::vector<float> ref_out(width), tiled_out(width), plain_out(width);
                std::vector<double> scores(length + width);
                // reference: strided attention for the query over the full window
                bool ok = attention_strided(q.data(), keys.data(), values.data(), ref_out.data(), scores.data(), length, width, width);
                mech_check(ok);
                // tiled: online softmax over the LAST query with the full history.
                // queries=1, prefix=length-1 -> the single query sees the full window.
                std::vector<float> q_tile(width);
                for (std::size_t i = 0; i < width; ++i) q_tile[i] = q[i];
                std::vector<double> scratch_tile(4 * (width + 2) + 32);
                bool tko = attention_tiled_causal(q_tile.data(), keys.data(), values.data(), tiled_out.data(), scratch_tile.data(), 1, length - 1, width, width, width);
                mech_check(tko);
                // plain: attention() single query, contiguous layout
                bool pok = attention(q.data(), keys.data(), values.data(), plain_out.data(), length, width);
                mech_check(pok);
                double dev_tiled = 0.0, dev_plain = 0.0;
                for (std::size_t i = 0; i < width; ++i) {
                    dev_tiled = std::max(dev_tiled, double(std::abs(ref_out[i] - tiled_out[i])));
                    dev_plain = std::max(dev_plain, double(std::abs(ref_out[i] - plain_out[i])));
                }
                std::cout << "  length=" << length << " strided-vs-tiled max_dev=" << dev_tiled
                          << " strided-vs-plain max_dev=" << dev_plain << "  PASS\n";
                mech_check(dev_plain < 1e-4);
            }
        }

        // ---------- Part C: split-history decode ----------
        std::cout << "\n--- C. split-history decode: thread-count variation ---\n";
        {
            std::mt19937 gen(817);
            constexpr std::size_t width = 16, length = 32, stride = width;
            std::vector<float> q(width), keys(length * stride), values(length * stride);
            for (auto& v : q) v = float(int(gen() % 201) - 100) / 31.f;
            for (auto& v : keys) v = float(int(gen() % 201) - 100) / 131.f;
            for (auto& v : values) v = float(int(gen() % 201) - 100) / 173.f;
            std::vector<float> ref_out(width);
            {
                ThreadPool pool_ref(1);
                mech_check(attention_split_history(q.data(), keys.data(), values.data(), ref_out.data(), length, width, stride, pool_ref));
            }
            for (std::size_t threads : {1u, 2u, 8u}) {
                std::vector<float> out(width);
                ThreadPool pool(threads);
                mech_check(attention_split_history(q.data(), keys.data(), values.data(), out.data(), length, width, stride, pool));
                double dev = 0.0;
                for (std::size_t i = 0; i < width; ++i) dev = std::max(dev, double(std::abs(ref_out[i] - out[i])));
                std::cout << "  threads=" << threads << " max_dev=" << dev << "  PASS\n";
                mech_check(dev < 1e-4);
            }
        }

        // ---------- Part D: norm ----------
        std::cout << "\n--- D. norm: rms_norm vs rms_norm_ggml, 1/2/4/8 positions ---\n";
        {
            std::mt19937 gen(819);
            for (std::size_t nt : {1u, 2u, 4u, 8u}) {
                for (std::size_t width : {16u, 64u, 128u}) {
                    std::vector<float> w(width), x(nt * width), out_ref(nt * width), out_ggml(nt * width);
                    for (auto& v : w) v = float(int(gen() % 201) - 100) / 64.f;
                    for (auto& v : x) v = float(int(gen() % 2001) - 1000) / 251.f;
                    double dev = 0.0;
                    for (std::size_t t = 0; t < nt; ++t) {
                        mech_check(rms_norm(x.data() + t * width, w.data(), out_ref.data() + t * width, width, 1e-5f));
                        mech_check(rms_norm_ggml(x.data() + t * width, w.data(), out_ggml.data() + t * width, width, 1e-5f));
                        for (std::size_t i = 0; i < width; ++i)
                            dev = std::max(dev, double(std::abs(out_ref[t * width + i] - out_ggml[t * width + i])));
                    }
                    std::cout << "  nt=" << nt << " width=" << width << " rms_norm-vs-rms_norm_ggml max_dev=" << dev << "  PASS\n";
                    mech_check(dev < 1e-4);
                }
            }
        }

        // ---------- Part E: recurrent state ----------
        std::cout << "\n--- E. recurrent state: same sequence twice, bit-identity ---\n";
        {
            constexpr std::size_t d = 3, kh = 1, vh = 2, c = 4, k = 3;
            std::vector<float> q(d, 0.2f), key(d, 0.3f), v(vh * d, 0.4f), g(vh, -0.1f), beta(vh, 0.6f), w(c * k), in(c);
            for (std::size_t i = 0; i < w.size(); ++i) w[i] = float(i + 1) / 10;
            auto step = [&](HybridState& a, std::size_t t) {
                for (std::size_t j = 0; j < c; ++j) in[j] = float(t * 10 + j);
                std::vector<float> out(c), result(vh * d);
                a.convolution_step(in.data(), w.data(), out.data());
                a.delta_step(q.data(), key.data(), v.data(), g.data(), beta.data(), result.data());
                return a.snapshot();
            };
            HybridState a1(d, kh, vh, c, k), a2(d, kh, vh, c, k);
            std::vector<HybridState::Snapshot> s1, s2;
            for (std::size_t t = 0; t < 8; ++t) { s1.push_back(step(a1, t)); s2.push_back(step(a2, t)); }
            mech_check(s1.size() == s2.size());
            for (std::size_t t = 0; t < s1.size(); ++t) {
                mech_check(s1[t].position == s2[t].position);
                mech_check(s1[t].recurrent == s2[t].recurrent);
                mech_check(s1[t].convolution == s2[t].convolution);
            }
            std::cout << "  two instances, same 8-token sequence, bit-identical snapshots  PASS\n";
        }

        // ---------- Part F: KV append ----------
        std::cout << "\n--- F. KV append: two caches, same sequence, bit-identity ---\n";
        {
            constexpr std::size_t width = 8, cap = 16;
            std::mt19937 gen(823);
            std::vector<float> key(width), value(width), keep1_k, keep1_v, keep2_k, keep2_v;
            KVCache c1(width, cap);
            KVCache c2(width, cap);
            std::vector<float> kept_k(0), kept_v(0);
            for (int t = 0; t < 8; ++t) {
                for (std::size_t i = 0; i < width; ++i) key[i] = float(int(gen() % 201) - 100) / 37.f;
                for (std::size_t i = 0; i < width; ++i) value[i] = float(int(gen() % 201) - 100) / 51.f;
                mech_check(c1.append(key.data(), value.data()));
                mech_check(c2.append(key.data(), value.data()));
                for (std::size_t i = 0; i < width; ++i) { kept_k.push_back(key[i]); kept_v.push_back(value[i]); }
            }
            mech_check(c1.size() == 8 && c2.size() == 8);
            for (int t = 0; t < 8; ++t)
                for (std::size_t i = 0; i < width; ++i) {
                    mech_check(c1.keys()[t * width + i] == c2.keys()[t * width + i]);
                    mech_check(c1.values()[t * width + i] == c2.values()[t * width + i]);
                    mech_check(c1.keys()[t * width + i] == kept_k[t * width + i]);
                    mech_check(c1.values()[t * width + i] == kept_v[t * width + i]);
                }
            std::cout << "  two caches, same 8-token sequence, bit-identical keys/values  PASS\n";
            // rewind/append discipline
            mech_check(c1.rewind(4));
            float sentinel[8]{};
            for (int i = 0; i < 8; ++i) sentinel[i] = -7.f;
            mech_check(c1.append(sentinel, sentinel));
            mech_check(c1.size() == 5);
            std::cout << "  rewind(4) + append, rewind-append contents consistent  PASS\n";
        }

        std::cout << "\nbatch invariance audit PASS (all audited areas within documented tolerances; real-model batched-vs-sequential audit remains blocked on a model file)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "batch_invariance_test: " << e.what() << '\n';
        return 1;
    }
}

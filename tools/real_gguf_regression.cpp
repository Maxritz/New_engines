#include "engine/dory2_model.h"
#include "engine/falcon_h1_model.h"
#include "engine/gguf.h"
#include "engine/llama_model.h"
#include "engine/quant.h"
#include "engine/qwen35_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

std::string find_arch(const std::string& path) {
    const auto m = engine::gguf::inspect(path);
    for (const auto& kv : m.metadata) {
        if (kv.key == "general.architecture" && kv.type == 8) return kv.value;
    }
    return "";
}

bool check_ptq1_0_kernel_parity() {
    const std::size_t rows = 256, cols = 512;
    const std::size_t nblk = rows * (cols / 128);
    std::mt19937 rng(7);
    std::vector<std::uint8_t> w(nblk * 28);
    for (std::size_t b = 0; b < nblk; ++b) {
        for (int i = 0; i < 24; ++i) w[b * 28 + i] = std::uint8_t(rng() % 243);
        for (int i = 24; i < 26; ++i) w[b * 28 + i] = std::uint8_t(rng() % 81);
        w[b * 28 + 26] = 0x00;
        w[b * 28 + 27] = 0x38; // 0.5 in binary16
    }
    std::vector<float> inp(cols * 4);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : inp) v = dist(rng);

    std::vector<float> y_fp32(rows), y_ref(rows);
    if (!engine::cpu::gemv_ptq1_0(w.data(), inp.data(), y_fp32.data(), rows, cols)) return false;
    for (std::size_t r = 0; r < rows; ++r) {
        float s = 0.0f;
        for (std::size_t b = 0; b < cols / 128; ++b) {
            float vals[128];
            engine::cpu::dequant_ptq1_0_block(w.data() + (r * (cols / 128) + b) * 28, vals);
            for (int j = 0; j < 128; ++j) s += vals[j] * inp[b * 128 + j];
        }
        y_ref[r] = s;
    }
    const float fp32_err = max_abs_diff(y_fp32, y_ref);

    auto q8 = engine::cpu::pack_ggml_cpu_q8_activations(inp.data(), 4, cols);
    std::vector<float> y_q8(rows * 4), y_q8_ref(rows * 4);
    if (!engine::cpu::gemm_q8_activations(143, w.data(), q8.data(), y_q8.data(), rows, cols, 4)) return false;
    constexpr unsigned powers[] = {1, 3, 9, 27, 81};
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t t = 0; t < 4; ++t) {
            float sum = 0.0f;
            for (std::size_t b = 0; b < cols / 128; ++b) {
                const auto* p = w.data() + (r * (cols / 128) + b) * 28;
                int q[128];
                std::size_t n = 0;
                for (std::size_t grp = 0; grp < 2; ++grp) {
                    const auto width = grp ? 8u : 16u, offset = grp ? 16u : 0u;
                    for (auto pw : powers)
                        for (std::size_t j = 0; j < width; ++j)
                            q[n++] = int((unsigned(std::uint8_t(unsigned(p[offset + j]) * pw)) * 3) >> 8) - 1;
                }
                for (std::size_t pw = 0; pw < 4; ++pw)
                    for (std::size_t j = 0; j < 2; ++j)
                        q[n++] = int((unsigned(std::uint8_t(unsigned(p[24 + j]) * powers[pw])) * 3) >> 8) - 1;
                float partial = 0.0f;
                for (std::size_t sub = 0; sub < 4; ++sub) {
                    const auto& act = q8[t * (cols / 32) + b * 4 + sub];
                    int dot = 0;
                    for (std::size_t j = 0; j < 32; ++j) dot += q[sub * 32 + j] * int(act.values[j]);
                    partial += act.scale * float(dot);
                }
                sum += engine::cpu::fp16_to_fp32(p + 26) * partial;
            }
            y_q8_ref[t * rows + r] = sum;
        }
    }
    const float q8_err = max_abs_diff(y_q8, y_q8_ref);
    const bool ok = (fp32_err < 1e-3f) && (q8_err < 1e-4f);
    std::printf("KERNEL  PTQ1_0 parity  fp32_err=%.3e  q8_c4_err=%.3e  %s\n",
                fp32_err, q8_err, ok ? "PASS" : "FAIL");
    return ok;
}

template <typename Model>
bool run_model(const std::string& label, Model& m, double load_ms,
               const std::vector<std::int32_t>& prompt, int n_decode,
               bool check_pf_dec_parity, float tol, std::int32_t* out_top1 = nullptr) {
    m.reset();
    const auto t0 = std::chrono::steady_clock::now();
    const auto lp = m.prefill(prompt);
    const auto t1 = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const bool fin_pf = all_finite(lp);
    auto tok = static_cast<std::int32_t>(std::max_element(lp.begin(), lp.end()) - lp.begin());
    if (out_top1) *out_top1 = tok;
    const float max_logit = lp.empty() ? 0.0f : lp[static_cast<std::size_t>(tok)];

    bool fin_dec = true;
    const auto td0 = std::chrono::steady_clock::now();
    std::int32_t last_tok = tok;
    for (int i = 0; i < n_decode; ++i) {
        const auto ld = m.decode(last_tok);
        fin_dec = fin_dec && all_finite(ld);
        last_tok = static_cast<std::int32_t>(std::max_element(ld.begin(), ld.end()) - ld.begin());
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double dc_ms = std::chrono::duration<double, std::milli>(td1 - td0).count() / n_decode;

    float pf_dec_err = 0.0f;
    if (check_pf_dec_parity) {
        m.reset();
        std::vector<float> ld;
        for (auto t : prompt) ld = m.decode(t);
        pf_dec_err = max_abs_diff(lp, ld);
    }
    const bool ok = fin_pf && fin_dec && (!check_pf_dec_parity || pf_dec_err <= tol);
    std::printf("%-42s  load=%6.1fms  pf%zu=%7.2fms (%7.1f t/s)  dec=%7.2fms (%6.2f t/s)  err=%.2e  top1=%-6d  max=%.3f  %s\n",
                label.c_str(), load_ms, prompt.size(), pf_ms, 1000.0 * prompt.size() / pf_ms,
                dc_ms, 1000.0 / dc_ms, pf_dec_err, tok, max_logit, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = (argc > 1) ? argv[1] : "/tmp/gguf_models";
    std::printf("int8_backend=%s  model_dir=%s\n", engine::cpu::quant_int8_backend_name(), dir.c_str());

    bool all_ok = check_ptq1_0_kernel_parity();
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        std::printf("SKIP: directory does not exist: %s\n", dir.c_str());
        return all_ok ? 0 : 1;
    }

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".gguf") files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());

    const std::vector<std::int32_t> p16 = {1, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160};
    const std::vector<std::int32_t> p4 = {1, 20, 30, 40};
    int passed = 0, failed = 0, skipped = 0;

    for (const auto& fp : files) {
        const std::string name = fp.filename().string();
        if (name.find("Bitnet-SmolLM-135M") != std::string::npos) {
            std::printf("%-42s  SKIP (known malformed upstream GGUF: missing blk.*.attn_norm.weight)\n", name.c_str());
            ++skipped;
            continue;
        }
        try {
            const std::string arch = find_arch(fp.string());
            const auto tl0 = std::chrono::steady_clock::now();
            if (arch == "llama" || arch == "qwen3moe") {
                engine::cpu::LlamaModel m(fp.string(), 128, 1024ULL << 20);
                const double lms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
                const bool ok = run_model(name, m, lms, p16, 4, true, 1e-3f);
                ok ? ++passed : ++failed;
                all_ok = all_ok && ok;
            } else if (arch == "falcon-h1") {
                engine::cpu::FalconH1Model m(fp.string(), 128, 1024ULL << 20);
                const double lms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
                const bool ok = run_model(name, m, lms, p16, 4, true, 1e-3f);
                ok ? ++passed : ++failed;
                all_ok = all_ok && ok;
            } else if (arch == "qwen35") {
                std::int32_t top_fp32 = -1, top_q8 = -2;
                {
                    engine::cpu::Qwen35Model m(fp.string(), 128, 1024ULL << 20, false);
                    const double lms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
                    const bool ok = run_model(name + " (fp32)", m, lms, p4, 2, false, 1e-3f, &top_fp32);
                    ok ? ++passed : ++failed;
                    all_ok = all_ok && ok;
                }
                const auto tq0 = std::chrono::steady_clock::now();
                {
                    engine::cpu::Qwen35Model m(fp.string(), 128, 1024ULL << 20, true);
                    const double lms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
                    const bool ok = run_model(name + " (q8a)", m, lms, p4, 2, false, 1e-3f, &top_q8);
                    const bool par = (top_fp32 == top_q8);
                    if (!par) std::printf("  ERROR: FP32 top1=%d != Q8a top1=%d\n", top_fp32, top_q8);
                    (ok && par) ? ++passed : ++failed;
                    all_ok = all_ok && ok && par;
                }
            } else if (arch == "dory2") {
                engine::cpu::Dory2Model m(fp.string(), 128, 4096ULL << 20);
                const double lms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
                const bool ok = run_model(name, m, lms, p4, 2, true, 1e-3f);
                ok ? ++passed : ++failed;
                all_ok = all_ok && ok;
            } else {
                std::printf("%-42s  SKIP (unsupported arch: %s)\n", name.c_str(), arch.c_str());
                ++skipped;
            }
        } catch (const std::exception& e) {
            std::printf("%-42s  FAIL (%s)\n", name.c_str(), e.what());
            ++failed;
            all_ok = false;
        }
    }

    std::printf("SUMMARY: passed=%d failed=%d skipped=%d\n", passed, failed, skipped);
    return all_ok ? 0 : 1;
}

// Engine-side turboq4 (planar-inspired 4-bit) KV quantization on the MoE model.
// Phases (one model alive at a time):
//  1) exact FP32 engine: prefill, capture logits + per-layer KV views.
//  2) turboq4 engine: prefill, compute logits drift + per-layer KV drift.
//  3) second turboq4 engine: cross-instance bit-identity check.
// Reports storage savings, drift (max abs delta + cosine), determinism, coarse
// prefill wall time (noisy, informational only), and the preflight result.
// NOT a parity claim and NOT lossless: the engine's opt-in 4-bit planar-inspired
// KV path; drift is approximation, never parity.
#include "engine/llama_model.h"
#include "engine/memory_preflight.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * b[i];
        na += double(a[i]) * a[i];
        nb += double(b[i]) * b[i];
    }
    if (!na || !nb) return 0.0;
    return dot / std::sqrt(na * nb);
}

struct LayerKv { std::vector<float> keys, values; };
struct ExactSnapshot {
    std::vector<float> logits;
    std::uint64_t storage_bytes = 0;
    std::vector<LayerKv> layers;
};

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: turboq4_kv_bench MODEL [--tokens N] [--context N] [--limit BYTES] [--threads N]\n";
            return 2;
        }
        const std::string path = argv[1];
        std::size_t tokens_n = 256, context = 2048;
        std::uint64_t limit = 400ull << 20;  // weight-alloc limit + conservative preflight estimate
        std::size_t threads = 2;
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--tokens" && i + 1 < argc) tokens_n = std::stoull(argv[++i]);
            else if (arg == "--context" && i + 1 < argc) context = std::stoull(argv[++i]);
            else if (arg == "--limit" && i + 1 < argc) limit = std::stoull(argv[++i]);
            else if (arg == "--threads" && i + 1 < argc) threads = std::stoull(argv[++i]);
            else { std::cerr << "unknown option: " << arg << "\n"; return 2; }
        }
        if (tokens_n == 0 || tokens_n > context) throw std::invalid_argument("tokens must be 1..context");
        std::cerr << "model=" << path << " tokens=" << tokens_n << " context=" << context << " limit=" << limit << " threads=" << threads << "\n";

        // Phase 1: exact FP32 baseline.
        ExactSnapshot exact;
        double wall_exact = 0.0;
        std::size_t layers = 0;
        std::vector<std::int32_t> ids;
        {
            engine::cpu::LlamaModel exact_model(path, context, limit);
            exact_model.set_threads(threads);
            // Deterministic token ids (same pattern as greedy_decode_window);
            // no tokenizer involved, works on any engine-loadable GGUF.
            const auto vocab = exact_model.vocab_size();
            const int mod = std::max<std::size_t>(vocab - 1, 1);
            ids.assign(tokens_n, 0);
            for (std::size_t i = 0; i < tokens_n; ++i) ids[i] = 1 + int((i * 131 + 17) % mod);
            auto t0 = std::chrono::steady_clock::now();
            exact.logits = exact_model.prefill(ids);
            auto t1 = std::chrono::steady_clock::now();
            wall_exact = std::chrono::duration<double>(t1 - t0).count();
            exact.storage_bytes = exact_model.kv_storage_bytes();
            layers = exact_model.moe_layer_count();
            for (std::size_t layer = 0; layer < layers; ++layer) {
                std::vector<float> k, v;
                exact_model.copy_kv_cache(layer, k, v);
                exact.layers.push_back({std::move(k), std::move(v)});
            }
        }

        // Phase 2: turboq4.
        std::vector<float> fast_logits;
        std::uint64_t fast_storage = 0;
        double wall_fast = 0.0;
        double worst_kv_cos = 1.0, worst_kv_abs = 0.0;
        {
            engine::cpu::LlamaModel fast_model(path, context, limit);
            fast_model.set_threads(threads);
            fast_model.set_kv_precision(engine::cpu::KVPrecision::TurboQ4);
            auto t2 = std::chrono::steady_clock::now();
            fast_logits = fast_model.prefill(ids);
            auto t3 = std::chrono::steady_clock::now();
            wall_fast = std::chrono::duration<double>(t3 - t2).count();
            fast_storage = fast_model.kv_storage_bytes();
            for (std::size_t layer = 0; layer < layers; ++layer) {
                std::vector<float> k, v;
                fast_model.copy_kv_cache(layer, k, v);
                if (k.size() != exact.layers[layer].keys.size() || k.empty()) continue;
                double kmax = 0, vmax = 0, kcos = 0, vcos = 0;
                for (std::size_t i = 0; i < k.size(); ++i) {
                    kmax = std::max(kmax, std::abs(double(k[i]) - double(exact.layers[layer].keys[i])));
                }
                for (std::size_t i = 0; i < v.size(); ++i) {
                    vmax = std::max(vmax, std::abs(double(v[i]) - double(exact.layers[layer].values[i])));
                }
                kcos = cosine(exact.layers[layer].keys, k);
                vcos = cosine(exact.layers[layer].values, v);
                const double worst = std::min(kcos, vcos);
                const double worst_abs = std::max(kmax, vmax);
                if (worst < worst_kv_cos) worst_kv_cos = worst;
                if (worst_abs > worst_kv_abs) worst_kv_abs = worst_abs;
            }
        }

        // Phase 3: cross-instance determinism.
        std::vector<float> fast2_logits;
        {
            engine::cpu::LlamaModel fast2_model(path, context, limit);
            fast2_model.set_threads(threads);
            fast2_model.set_kv_precision(engine::cpu::KVPrecision::TurboQ4);
            fast2_logits = fast2_model.prefill(ids);
        }

        std::cout << "=== turboq4 KV evidence (approximation, not parity) ===\n";
        std::cout << "tokens=" << tokens_n << " context=" << context << " layers=" << layers << "\n";
        std::cout << "prefill wall (noisy, informational only): exact=" << wall_exact << "s turboq4=" << wall_fast << "s\n";
        std::cout << "engine-reported logical KV storage bytes: exact=" << exact.storage_bytes
                  << " turboq4=" << fast_storage
                  << " ratio=" << (exact.storage_bytes ? double(fast_storage) / double(exact.storage_bytes) : 0.0) << "\n";
        double max_abs = 0, dot = 0, na = 0, nb = 0;
        std::size_t ia = 0, ib = 0;
        for (std::size_t i = 0; i < exact.logits.size(); ++i) {
            const double d = std::abs(double(exact.logits[i]) - double(fast_logits[i]));
            max_abs = std::max(max_abs, d);
            dot += double(exact.logits[i]) * fast_logits[i];
            na += double(exact.logits[i]) * exact.logits[i];
            nb += double(fast_logits[i]) * fast_logits[i];
            if (fast_logits[i] > fast_logits[ib]) ib = i;
            if (exact.logits[i] > exact.logits[ia]) ia = i;
        }
        std::cout << "logits: max_abs_delta=" << max_abs << " cosine=" << (na && nb ? dot / std::sqrt(na * nb) : 0.0)
                  << " argmax_exact=" << ia << " argmax_turboq4=" << ib << " argmax_match=" << (ia == ib) << "\n";
        bool det = true;
        for (std::size_t i = 0; i < fast_logits.size(); ++i) det = det && (fast2_logits[i] == fast_logits[i]);
        std::cout << "determinism: bit-identical across instances = " << (det ? "YES" : "NO") << "\n";
        std::cout << "per-layer KV drift: worst_cos=" << worst_kv_cos << " worst_max_abs=" << worst_kv_abs << "\n";
        std::cout << "preflight: all three phases loaded (refusal would have been reported/exited above)\n";
        std::cout << "note: turboq4 KV is an approximation (4-bit planar-inspired), never lossless parity\n";
        return 0;
    } catch (const engine::cpu::PreflightRefused& e) {
        std::cerr << "PREFLIGHT REFUSED: " << e.what() << "\n";
        return 3;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

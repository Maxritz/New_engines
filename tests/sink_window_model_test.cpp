// Parity gate: opt-in windowed sink attention vs the exact default path.
// window >= context is expected to be bit-near-exact (same correction tolerances
// as the tiled attention gate). window < context is a documented approximation;
// it must produce finite logits but is NOT asserted to match the exact path.
// V-pruning (rolling-window tokens only; sinks are never pruned) is
// labeled approximation, not lossless parity.
//
// This test uses a single resident LlamaModel per phase (reset + reconfigure)
// because the MoE model at this size does not fit two resident copies in RAM
// on a shared box. Assertions and tolerances are unchanged; only model lifetime
// changed.
#include "engine/llama_model.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;

static bool finite(const std::vector<float>& v) {
    for (auto x : v) if (!std::isfinite(x)) return false;
    return true;
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 4) { std::cerr << "usage: sink_window_model_test MODEL [--working-set MB]\n"; return 2; }
        const std::string model_path = argv[1];
        std::uint64_t weight_budget = 256ull << 20;  // tinyllama gate default; override with --working-set
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--working-set" && i + 1 < argc) weight_budget = std::stoull(argv[++i]) << 20;
            else { std::cerr << "usage: sink_window_model_test MODEL [--working-set MB]\n"; return 2; }
        }
        constexpr std::size_t kContext = 256;
        constexpr std::size_t kSinks = 4;
        const std::uint64_t kWeightBudget = weight_budget;

        LlamaModel m(model_path, kContext, kWeightBudget);
        m.set_threads(2);
        const int vocab_size = int(m.vocab_size());
        auto check_close = [&](const std::vector<float>& a, const std::vector<float>& b, const char* what) {
            if (a.size() != b.size()) throw std::runtime_error("logit size mismatch");
            for (std::size_t i = 0; i < a.size(); ++i) {
                const double d = std::abs(double(a[i]) - b[i]);
                if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || d > 0.0005 + 0.0002 * std::abs(a[i]))
                    throw std::runtime_error(std::string("windowed exact parity failure: ") + what);
            }
        };
        auto check_finite = [&](const std::vector<float>& v, const char* what) {
            if (!finite(v)) throw std::runtime_error(std::string("non-finite logits: ") + what);
        };
        double worst = 0.0; std::size_t count = 0;

        // ---- Phase 1: window >= context, sinks pinned ----
        for (int prefix : {0, 7}) {
            std::vector<std::vector<float>> exact_out, windowed_out;
            {   // exact (default) sequence
                m.reset();
                m.set_windowed_sink_attention(0, 0);
                for (int i = 0; i < prefix; ++i) {
                    const int tok = 1 + (i * 29 + 3) % (vocab_size - 1);
                    exact_out.push_back(m.decode(tok));
                }
                std::vector<std::int32_t> ids(8);
                for (int i = 0; i < 8; ++i) ids[i] = 1 + (i * 97 + 17) % (vocab_size - 1);
                exact_out.push_back(m.prefill_all_logits(ids));
                for (int i = 0; i < 8; ++i) {
                    const int tok = 1 + (i * 131 + 23) % (vocab_size - 1);
                    exact_out.push_back(m.decode(tok));
                }
            }
            {   // windowed sequence (same config, reset between)
                m.reset();
                m.set_windowed_sink_attention(kContext, kSinks);
                for (int i = 0; i < prefix; ++i) {
                    const int tok = 1 + (i * 29 + 3) % (vocab_size - 1);
                    windowed_out.push_back(m.decode(tok));
                }
                std::vector<std::int32_t> ids(8);
                for (int i = 0; i < 8; ++i) ids[i] = 1 + (i * 97 + 17) % (vocab_size - 1);
                windowed_out.push_back(m.prefill_all_logits(ids));
                for (int i = 0; i < 8; ++i) {
                    const int tok = 1 + (i * 131 + 23) % (vocab_size - 1);
                    windowed_out.push_back(m.decode(tok));
                }
            }
            for (std::size_t i = 0; i < exact_out.size(); ++i) {
                check_close(exact_out[i], windowed_out[i], i == 0 ? "prefix decode" : (i == 1 ? "prefill" : "suffix decode"));
                worst = std::max(worst, [&]{ double w = 0.0; for (std::size_t j = 0; j < exact_out[i].size(); ++j) w = std::max(w, std::abs(double(exact_out[i][j]) - double(windowed_out[i][j]))); return w; }());
            }
            count += exact_out.size();
        }
        std::cout << "phase1 (window>=context): values=" << count << " max_abs=" << worst << "\n";

        // ---- Phase 2: window < context is documented approximation ----
        {
            m.reset();
            m.set_windowed_sink_attention(0, 0);
            std::vector<std::int32_t> long_ids(40);
            for (int i = 0; i < 40; ++i) long_ids[i] = 1 + (i * 97 + 17) % (vocab_size - 1);
            auto exact_out = m.prefill(long_ids);
            m.reset();
            m.set_windowed_sink_attention(32, kSinks);
            auto small_out = m.prefill(long_ids);
            check_finite(small_out, "windowed<context prefill");
            check_finite(exact_out, "reference prefill");
            double approx_delta = 0.0;
            for (std::size_t i = 0; i < small_out.size(); ++i)
                approx_delta = std::max(approx_delta, std::abs(double(small_out[i]) - double(exact_out[i])));
            if (approx_delta < 1e-9) throw std::runtime_error("windowed<context should differ from exact path");
            std::cout << "phase2 (window=32<context): approx delta=" << approx_delta << " (documented approximation, not parity)\n";
        }

        // ---- Phase 3: V-pruning is documented approximation ----
        {
            m.reset();
            m.set_windowed_sink_attention(kContext, kSinks);
            m.set_v_prune_margin(1.0f);   // set BEFORE any positions are committed
            auto prune_prefill = m.prefill_all_logits({1, 2, 3, 4, 5});  // prefill: unpruned, exact
            check_finite(prune_prefill, "pruned-prefill (must stay exact)");
            auto prune_decode = m.decode(1);
            check_finite(prune_decode, "pruned decode");
            m.reset();
            m.set_v_prune_margin(0.0f);
            auto prune_exact_prefill = m.prefill_all_logits({1, 2, 3, 4, 5});
            check_finite(prune_exact_prefill, "unpruned windowed prefill");
            auto prune_exact_decode = m.decode(1);
            check_finite(prune_exact_decode, "unpruned decode");
            // Prefill paths must agree (both exact) — prefill never prunes.
            check_close(prune_prefill, prune_exact_prefill, "prefill agreement with margin set");
            // Decode paths must differ (pruned V reads).
            double prune_delta = 0.0;
            for (std::size_t i = 0; i < prune_decode.size(); ++i)
                prune_delta = std::max(prune_delta, std::abs(double(prune_decode[i]) - double(prune_exact_decode[i])));
            if (prune_delta < 1e-9) throw std::runtime_error("pruned decode must differ from unpruned decode");
            std::cout << "phase3 (v-prune margin=1.0): decode delta=" << prune_delta << " (documented approximation, not parity)\n";
        }

        // ---- Phase 3b: windowed sink attention through the sequence paths ----
        {
            m.reset();
            m.set_windowed_sink_attention(0, 0);
            m.create_sequence(1); m.create_sequence(2);
            auto a = m.prefill_sequence_all_logits(1, {1, 2, 3, 4, 5, 6, 7, 8});
            auto a2 = m.prefill_sequence_all_logits(2, {9, 10, 11});
            std::vector<engine::cpu::SequenceToken> batch{{1, 12}, {2, 13}};
            auto da = m.decode_sequences(batch);
            m.remove_sequence(1); m.remove_sequence(2);

            m.reset();
            m.set_windowed_sink_attention(kContext, kSinks);
            m.create_sequence(1); m.create_sequence(2);
            auto b = m.prefill_sequence_all_logits(1, {1, 2, 3, 4, 5, 6, 7, 8});
            auto b2 = m.prefill_sequence_all_logits(2, {9, 10, 11});
            auto db = m.decode_sequences(batch);
            m.remove_sequence(1); m.remove_sequence(2);
            check_close(a, b, "sequence prefill");
            check_close(a2, b2, "sequence prefill [2]");
            check_close(da[0], db[0], "sequence decode [0]");
            check_close(da[1], db[1], "sequence decode [1]");
            std::cout << "phase3b (sequence paths): sequence prefill + batched decode match exact\n";
        }

        // ---- Phase 4: argument validation (main instance — no extra resident models) ----
        try { m.set_windowed_sink_attention(kContext + 1, kSinks); throw std::runtime_error("should throw"); }
        catch (const std::invalid_argument&) {}
        try { m.set_windowed_sink_attention(32, 32); throw std::runtime_error("should throw"); }
        catch (const std::invalid_argument&) {}
        try { m.set_v_prune_margin(std::nanf("")); throw std::runtime_error("should throw"); }
        catch (const std::invalid_argument&) {}
        {   // reset-after-disable sanity: disable windowed config and continue using the instance
            m.reset();
            m.set_windowed_sink_attention(kContext, kSinks);
            m.set_windowed_sink_attention(0, 0);
        }
        std::cout << "phase4 (validation): rejected out-of-range configs and NaN margin\n";
        std::cout << "SINK WINDOW TEST OK\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
    return 0;
}

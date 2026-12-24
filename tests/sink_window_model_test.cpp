// Parity gate: opt-in windowed sink attention vs the exact default path.
// window >= context is expected to be bit-near-exact (same correction tolerances
// as the tiled attention gate). window < context is a documented approximation;
// it must produce finite logits but is NOT asserted to match the exact path.
// V-pruning (rolling-window tokens only; sinks are never pruned) is
// labeled approximation, not lossless parity.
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
        if (argc != 2) { std::cerr << "usage: sink_window_model_test MODEL\n"; return 2; }
        const std::string model_path = argv[1];
        constexpr std::size_t kContext = 256;
        constexpr std::size_t kSinks = 4;

        // ---- Phase 1: window >= context, sinks pinned ----
        LlamaModel exact(model_path, kContext, 256ull << 20);
        LlamaModel windowed(model_path, kContext, 256ull << 20);
        windowed.set_windowed_sink_attention(kContext, kSinks);  // window == context
        exact.set_threads(2); windowed.set_threads(2);
        double worst = 0.0; std::size_t count = 0;
        auto check_close = [&](const std::vector<float>& a, const std::vector<float>& b, const char* what) {
            if (a.size() != b.size()) throw std::runtime_error("logit size mismatch");
            for (std::size_t i = 0; i < a.size(); ++i) {
                const double d = std::abs(double(a[i]) - b[i]);
                worst = std::max(worst, d); ++count;
                if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || d > 0.0005 + 0.0002 * std::abs(a[i]))
                    throw std::runtime_error(std::string("windowed exact parity failure: ") + what);
            }
        };
        auto check_finite = [&](const std::vector<float>& v, const char* what) {
            if (!finite(v)) throw std::runtime_error(std::string("non-finite logits: ") + what);
        };
        for (int prefix : {0, 7}) {
            exact.reset(); windowed.reset();
            for (int i = 0; i < prefix; ++i) {
                const int tok = 1 + (i * 29 + 3) % (exact.vocab_size() - 1);
                check_close(exact.decode(tok), windowed.decode(tok), "prefix decode");
            }
            std::vector<std::int32_t> ids(8);
            for (int i = 0; i < 8; ++i) ids[i] = 1 + (i * 97 + 17) % (exact.vocab_size() - 1);
            check_close(exact.prefill_all_logits(ids), windowed.prefill_all_logits(ids), "prefill");
            for (int i = 0; i < 8; ++i) {
                const int tok = 1 + (i * 131 + 23) % (exact.vocab_size() - 1);
                check_close(exact.decode(tok), windowed.decode(tok), "suffix decode");
            }
        }
        std::cout << "phase1 (window>=context): values=" << count << " max_abs=" << worst << "\n";

        // ---- Phase 2: window < context is documented approximation ----
        LlamaModel small_exact(model_path, kContext, 256ull << 20);
        LlamaModel small_windowed(model_path, kContext, 256ull << 20);
        small_windowed.set_windowed_sink_attention(32, kSinks);
        std::vector<std::int32_t> long_ids(40);
        for (int i = 0; i < 40; ++i) long_ids[i] = 1 + (i * 97 + 17) % (small_exact.vocab_size() - 1);
        auto small_out = small_windowed.prefill(long_ids);
        check_finite(small_out, "windowed<context prefill");
        auto exact_out = small_exact.prefill(long_ids);
        check_finite(exact_out, "reference prefill");
        double approx_delta = 0.0;
        for (std::size_t i = 0; i < small_out.size(); ++i)
            approx_delta = std::max(approx_delta, std::abs(double(small_out[i]) - double(exact_out[i])));
        // Sanity only: window < context must differ from exact (documented approximation).
        // Do NOT assert a threshold — we only assert the outputs differ and are finite.
        if (approx_delta < 1e-9) throw std::runtime_error("windowed<context should differ from exact path");
        std::cout << "phase2 (window=32<context): approx delta=" << approx_delta << " (documented approximation, not parity)\n";

        // ---- Phase 3: V-pruning is documented approximation ----
        // Pruning applies to decode only; prefill must NOT prune (exact path).
        LlamaModel prune(model_path, kContext, 256ull << 20);
        prune.set_windowed_sink_attention(kContext, kSinks);
        prune.set_v_prune_margin(1.0f);   // set BEFORE any positions are committed
        prune.set_threads(2);
        auto prune_prefill = prune.prefill_all_logits({1, 2, 3, 4, 5});  // prefill: unpruned, exact
        check_finite(prune_prefill, "pruned-prefill (must stay exact)");
        auto prune_decode = prune.decode(1);
        check_finite(prune_decode, "pruned decode");
        LlamaModel prune_exact(model_path, kContext, 256ull << 20);
        prune_exact.set_windowed_sink_attention(kContext, kSinks);
        prune_exact.set_threads(2);
        auto prune_exact_prefill = prune_exact.prefill_all_logits({1, 2, 3, 4, 5});
        check_finite(prune_exact_prefill, "unpruned windowed prefill");
        auto prune_exact_decode = prune_exact.decode(1);
        check_finite(prune_exact_decode, "unpruned decode");
        // Prefill paths must agree (both exact) — prefill never prunes.
        check_close(prune_prefill, prune_exact_prefill, "prefill agreement with margin set");
        // Decode paths must differ (pruned V reads).
        double prune_delta = 0.0;
        for (std::size_t i = 0; i < prune_decode.size(); ++i)
            prune_delta = std::max(prune_delta, std::abs(double(prune_decode[i]) - double(prune_exact_decode[i])));
        if (prune_delta < 1e-9) throw std::runtime_error("pruned decode must differ from unpruned decode");
        std::cout << "phase3 (v-prune margin=1.0): decode delta=" << prune_delta << " (documented approximation, not parity)\n";

        // ---- Phase 3b: windowed sink attention through the sequence paths ----
        {
            LlamaModel seq_exact(model_path, kContext, 256ull << 20);
            LlamaModel seq_windowed(model_path, kContext, 256ull << 20);
            seq_windowed.set_windowed_sink_attention(kContext, kSinks);
            seq_exact.set_threads(2); seq_windowed.set_threads(2);
            seq_exact.create_sequence(1); seq_windowed.create_sequence(1);
            seq_exact.create_sequence(2); seq_windowed.create_sequence(2);
            auto a = seq_exact.prefill_sequence_all_logits(1, {1, 2, 3, 4, 5, 6, 7, 8});
            auto b = seq_windowed.prefill_sequence_all_logits(1, {1, 2, 3, 4, 5, 6, 7, 8});
            check_close(a, b, "sequence prefill");
            auto a2 = seq_exact.prefill_sequence_all_logits(2, {9, 10, 11});
            auto b2 = seq_windowed.prefill_sequence_all_logits(2, {9, 10, 11});
            check_close(a2, b2, "sequence prefill [2]");
            std::vector<engine::cpu::SequenceToken> batch{{1, 12}, {2, 13}};
            auto da = seq_exact.decode_sequences(batch);
            auto db = seq_windowed.decode_sequences(batch);
            check_close(da[0], db[0], "sequence decode [0]");
            check_close(da[1], db[1], "sequence decode [1]");
            std::cout << "phase3b (sequence paths): sequence prefill + batched decode match exact\n";
        }

        // ---- Phase 4: argument validation ----
        try { LlamaModel bad(model_path, kContext, 256ull << 20); bad.set_windowed_sink_attention(kContext + 1, kSinks); throw std::runtime_error("should throw"); }
        catch (const std::invalid_argument&) {}
        try { LlamaModel bad(model_path, kContext, 256ull << 20); bad.set_windowed_sink_attention(32, 32); throw std::runtime_error("should throw"); }
        catch (const std::invalid_argument&) {}
        try { LlamaModel bad(model_path, kContext, 256ull << 20); bad.set_v_prune_margin(std::nanf("")); throw std::runtime_error("should throw"); }
        catch (const std::invalid_argument&) {}
        { LlamaModel disabled(model_path, kContext, 256ull << 20);
          disabled.set_windowed_sink_attention(kContext, kSinks); disabled.set_windowed_sink_attention(0, 0);
          disabled = LlamaModel(model_path, kContext, 256ull << 20); }  // reset-after-disable sanity
        std::cout << "phase4 (validation): rejected out-of-range configs and NaN margin\n";
        std::cout << "SINK WINDOW TEST OK\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
    return 0;
}

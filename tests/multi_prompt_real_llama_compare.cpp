// Multi-prompt, longer-context native CPU vs pinned llama.cpp comparison.
//
// Diagnostics report mismatch; --strict gates argmax agreement (and optionally
// a numeric threshold). Not an inference or routing test.
//
// Usage:
//   multi_prompt_real_llama_compare MODEL KIND [options]
//     MODEL   path to a GGUF (llama, qwen35 or falcon-h1 architecture)
//     KIND    llama | qwen35 | falcon | bonsai (bonsai uses the qwen35 path)
// Options:
//   --strict           exit 1 if any argmax differs or any max_abs exceeds --max-abs
//   --max-abs A        numeric gate for --strict (default 0.5, report-only otherwise)
//   --prompts N        number of prompts (default 3)
//   --length L         prompt length per prompt (default 32)
//   --decode D         extra decode tokens after the prompt (default 8)
//   --context C        native/reference context (default 96)
//   --threads T         reference decode threads (default 1)
//   --fp32             use the FP32-activation path (diagnostic; not the faithful path)
//   --q8               use the engine's Q8 activation packing (default; matches the reference)
//   --bench            interleaved rounds with reset between; prints median timing
//   --rounds R         benchmark rounds per prompt (default 5)
#include "engine/llama_model.h"
#include "engine/qwen35_model.h"
#include "engine/falcon_h1_model.h"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string model;
    std::string kind;
    bool strict = false;
    double max_abs = 0.5;
    std::size_t prompts = 3;
    std::size_t length = 32;
    std::size_t decode = 8;
    std::size_t context = 96;
    int threads = 1;
    bool q8 = true;
    bool bench = false;
    std::size_t rounds = 5;
};

struct StepResult {
    std::size_t prompt;
    std::size_t position;
    double max_abs;
    double rel_rms;
    bool argmax_match;
    std::int32_t native_argmax;
    std::int32_t ref_argmax;
};

static StepResult compare(const std::vector<float>& native, const float* ref,
                         std::size_t vocab, std::size_t prompt, std::size_t position) {
    StepResult r{prompt, position, 0.0, 0.0, false, 0, 0};
    double sq = 0.0, ref_sq = 0.0;
    const std::size_t n = std::min(native.size(), vocab);
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(native[i]) || !std::isfinite(ref[i])) throw std::runtime_error("non-finite logits");
        const double e = double(native[i]) - double(ref[i]);
        r.max_abs = std::max(r.max_abs, std::abs(e));
        sq += e * e;
        ref_sq += double(ref[i]) * ref[i];
    }
    r.rel_rms = std::sqrt(sq / std::max(ref_sq, 1e-30));
    r.native_argmax = int(std::max_element(native.begin(), native.end()) - native.begin());
    r.ref_argmax = int(std::max_element(ref, ref + n) - ref);
    r.argmax_match = (r.native_argmax == r.ref_argmax);
    return r;
}

struct NativeModel {
    enum Kind { Llama, Qwen35, Falcon };
    Kind kind;
    std::unique_ptr<engine::cpu::LlamaModel> llama;
    std::unique_ptr<engine::cpu::Qwen35Model> qwen;
    std::unique_ptr<engine::cpu::FalconH1Model> falcon;

    explicit NativeModel(const Options& o) {
        if (o.kind == "llama") {
            kind = Llama;
            llama = std::make_unique<engine::cpu::LlamaModel>(o.model, o.context, 2ull << 30);
            if (o.q8) llama->set_ggml_q8_activations(true);
        } else if (o.kind == "qwen35" || o.kind == "bonsai") {
            kind = Qwen35;
            qwen = std::make_unique<engine::cpu::Qwen35Model>(o.model, o.context, 2ull << 30, o.q8);
        } else if (o.kind == "falcon") {
            kind = Falcon;
            falcon = std::make_unique<engine::cpu::FalconH1Model>(o.model, o.context, 2ull << 30, o.q8);
        } else {
            throw std::invalid_argument("unknown kind: " + o.kind);
        }
    }
    std::size_t vocab_size() const {
        if (kind == Llama) return llama->vocab_size();
        if (kind == Qwen35) return qwen->vocab_size();
        return falcon->vocab_size();
    }
    std::vector<float> decode(std::int32_t token) const {
        if (kind == Llama) return llama->decode(token);
        if (kind == Qwen35) return qwen->decode(token);
        return falcon->decode(token);
    }
    void reset() {
        if (kind == Llama) llama->reset();
        else if (kind == Qwen35) qwen->reset();
        else falcon->reset();
    }
};

static Options parse(int argc, char** argv) {
    if (argc < 3) throw std::invalid_argument("usage: multi_prompt_real_llama_compare MODEL KIND [options]");
    Options o{argv[1], std::string(argv[2])};
    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--strict") o.strict = true;
        else if (arg == "--max-abs") o.max_abs = std::stod(next());
        else if (arg == "--prompts") o.prompts = std::stoull(next());
        else if (arg == "--length") o.length = std::stoull(next());
        else if (arg == "--decode") o.decode = std::stoull(next());
        else if (arg == "--context") o.context = std::stoull(next());
        else if (arg == "--threads") o.threads = std::stoi(next());
        else if (arg == "--q8") o.q8 = true;
        else if (arg == "--fp32") o.q8 = false;
        else if (arg == "--bench") o.bench = true;
        else if (arg == "--rounds") o.rounds = std::stoull(next());
        else throw std::invalid_argument("unknown option: " + arg);
    }
    if (o.prompts < 1 || o.length < 1 || o.rounds < 1) throw std::invalid_argument("invalid arguments");
    if (o.length + o.decode - 1 > o.context) throw std::invalid_argument("length+decode exceeds context");
    return o;
}

// Deterministic, distinct content per prompt and step.
static int prompt_token(std::size_t prompt, std::size_t step, std::size_t vocab) {
    return int(1 + (prompt * 733u + step * 17u + 7u) % (vocab - 2));
}

struct IterResult {
    double native_ms = 0.0;
    double ref_ms = 0.0;
    std::vector<StepResult> steps; // indices are (prompt, position)
};

// Run one iteration: native decodes the whole prompt+decode segment, a fresh
// reference context decodes the same tokens, then compare logits per step.
static IterResult run_iteration(const Options& o, std::size_t prompt_index, NativeModel& native, llama_context* ref_ctx) {
    const auto vocab = native.vocab_size();
    const std::size_t n_tokens = o.length + o.decode;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> native_logits(n_tokens);
    for (std::size_t t = 0; t < n_tokens; ++t) native_logits[t] = native.decode(prompt_token(prompt_index, t, vocab));
    auto t1 = std::chrono::steady_clock::now();

    auto t2 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> ref_logits(n_tokens);
    for (std::size_t t = 0; t < n_tokens; ++t) {
        llama_token token = prompt_token(prompt_index, t, vocab);
        auto batch = llama_batch_get_one(&token, 1);
        if (llama_decode(ref_ctx, batch)) throw std::runtime_error("llama decode");
        auto* ref = llama_get_logits_ith(ref_ctx, -1);
        if (!ref) throw std::runtime_error("missing logits");
        ref_logits[t].assign(ref, ref + vocab);
    }
    auto t3 = std::chrono::steady_clock::now();

    IterResult r;
    r.native_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.ref_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    for (std::size_t t = 0; t < n_tokens; ++t) {
        r.steps.push_back(compare(native_logits[t], ref_logits[t].data(), vocab, prompt_index, t));
    }
    return r;
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2.0;
}

static llama_context* open_context(llama_model* model, const Options& o) {
    auto cp = llama_context_default_params();
    cp.n_ctx = int(o.context); cp.n_batch = int(o.context); cp.n_ubatch = int(o.context);
    cp.n_threads = o.threads; cp.n_threads_batch = o.threads;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context");
    return ctx;
}

} // namespace

int main(int argc, char** argv) {
    try {
        auto o = parse(argc, argv);

        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        auto* model = llama_model_load_from_file(o.model.c_str(), mp);
        if (!model) { llama_backend_free(); throw std::runtime_error("llama load"); }

        int argmax_failures = 0;
        double overall_max = 0.0;

        for (std::size_t p = 0; p < o.prompts; ++p) {
            NativeModel native(o); // fresh state for every prompt
            std::vector<double> native_round_ms, ref_round_ms;
            IterResult first_iter;
            const std::size_t n_rounds = o.bench ? o.rounds : 1;

            for (std::size_t round = 0; round < n_rounds; ++round) {
                if (round > 0) native.reset();
                auto* ctx = open_context(model, o);
                auto iter = run_iteration(o, p, native, ctx);
                llama_free(ctx);
                native_round_ms.push_back(iter.native_ms);
                ref_round_ms.push_back(iter.ref_ms);
                if (round == 0) first_iter = iter;
            }

            double prompt_max = 0.0;
            int prompt_mismatches = 0;
            for (auto& r : first_iter.steps) {
                prompt_max = std::max(prompt_max, r.max_abs);
                if (!r.argmax_match) ++prompt_mismatches;
                overall_max = std::max(overall_max, r.max_abs);
            }
            argmax_failures += prompt_mismatches;

            for (auto& r : first_iter.steps) {
                std::cout << "prompt=" << p << " position=" << r.position
                          << " max_abs=" << r.max_abs
                          << " rel_rms=" << r.rel_rms
                          << " native_argmax=" << r.native_argmax
                          << " ref_argmax=" << r.ref_argmax
                          << (r.argmax_match ? " match" : " MISMATCH") << "\n";
            }
            std::cout << "prompt=" << p
                      << " native_ms=" << median(native_round_ms)
                      << " ref_ms=" << median(ref_round_ms)
                      << " max_abs=" << prompt_max
                      << " argmax_mismatches=" << prompt_mismatches << "\n";
        }

        std::cout << "summary prompts=" << o.prompts
                  << " tokens_per_prompt=" << (o.length + o.decode)
                  << " context=" << o.context
                  << " q8=" << (o.q8 ? "on" : "off")
                  << " overall_max_abs=" << overall_max
                  << " argmax_mismatches=" << argmax_failures << "\n";

        llama_model_free(model);
        llama_backend_free();

        if (o.strict) {
            if (argmax_failures > 0) {
                std::cerr << "STRICT FAILED: " << argmax_failures << " argmax mismatch(es)\n";
                return 1;
            }
            if (overall_max > o.max_abs) {
                std::cerr << "STRICT FAILED: max_abs " << overall_max << " > " << o.max_abs << "\n";
                return 1;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

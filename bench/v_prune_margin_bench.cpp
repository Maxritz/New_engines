// V-pruning margin measurement (evidence, not a gate).
//
// Baseline: default-exact (no flags set). Flag: windowed sink attention with
// margin m. window >= context so the windowed pipeline is exact; the ONLY
// approximation introduced by the flag is the decode-time V-pruning threshold.
//
// Reports per margin: forward KL(ref -> flag), argmax identity, max |delta|.
// Prefill outputs must match (prefill never prunes) — measured and printed.
// Also reports prefill/decode ms-per-token (mean over repeats) and a V-read
// reduction count (kept vs total rolling tokens, sinks pinned) measured through
// the engine's attention_windowed op — sinks are never pruned.
// Timing numbers are noisy-box, small-sample (2 vCPU shared host); they are
// NOT a parity or absolute-performance claim.
//
// Usage:
//   v_prune_margin_bench MODEL.gguf [--margins 0.5,1.0,2.0] [--max-tokens N]
//                                   [--decode N] [--threads N] [--working-set MB]
//                                   [--repeats N]
//
// Exit codes: 0 success, 1 measurement/usage error.

#include "engine/llama_model.h"
#include "engine/ops.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static std::string cpu_name() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("model name", 0) == 0) return line.substr(line.find(':') + 1);
    return "unknown";
}
static std::string git_head() {
    FILE* p = popen("git rev-parse HEAD 2>/dev/null", "r");
    if (!p) return "unknown";
    char buf[256]{};
    std::string out;
    if (fgets(buf, sizeof(buf), p) != nullptr) out = buf;
    pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    return out.empty() ? "unknown" : out;
}
static std::vector<float> softmax(const std::vector<float>& logits) {
    if (logits.empty()) return {};
    std::vector<float> p(logits.size(), 0.0f);
    float m = *std::max_element(logits.begin(), logits.end());
    double denom = 0.0;
    for (float x : logits) denom += std::exp(double(x - m));
    const double floor = 1e-30;
    for (std::size_t i = 0; i < logits.size(); ++i)
        p[i] = float(std::max(std::exp(double(logits[i] - m)) / denom, floor));
    double sum = 0.0; for (float x : p) sum += x;
    for (std::size_t i = 0; i < p.size(); ++i) p[i] = float(double(p[i]) / sum);
    return p;
}
static double forward_kl(const std::vector<float>& r, const std::vector<float>& f) {
    if (r.size() != f.size()) return std::numeric_limits<double>::infinity();
    double kl = 0.0;
    auto clamp = [](float x) { return std::max(x, 1e-30f); };
    for (std::size_t i = 0; i < r.size(); ++i) {
        double a = clamp(r[i]), b = clamp(f[i]);
        if (a > 0.0 && b > 0.0) kl += a * std::log(a / b);
    }
    return kl;
}
static int argmax_of(const std::vector<float>& v) {
    int best = -1; float bestv = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < v.size(); ++i) if (v[i] > bestv) { bestv = v[i]; best = int(i); }
    return best;
}
static double max_abs_delta(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, double(std::abs(a[i] - b[i])));
    return m;
}

struct Measured {
    std::vector<std::vector<float>> positions;   // [0] = prefill last-token, then decode steps
    double prefill_ms = 0.0;   // last-token prefill wall time
    double decode_ms = 0.0;    // total decode wall time (sum of decode calls)
    std::size_t decode_count = 0;
};

static Measured measure(engine::cpu::LlamaModel& m, const std::vector<std::int32_t>& ids, std::size_t decode) {
    Measured out;
    int mod = std::max(int(m.vocab_size()) - 1, 1);
    const auto t0 = std::chrono::steady_clock::now();
    out.positions.push_back(m.prefill(ids));
    const auto t1 = std::chrono::steady_clock::now();
    out.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.decode_count = decode;
    for (std::size_t d = 0; d < decode; ++d) {
        out.positions.push_back(m.decode(1 + int((d * 71 + 23) % mod)));
    }
    const auto t2 = std::chrono::steady_clock::now();
    out.decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return out;
}

// Per-epoch timing: measure() keyed to caller-timed wall clock. Reset between
// repeats keeps KV state from leaking into the next measurement.
struct RepeatStats {
    std::size_t repeats = 0;
    double prefill_ms_mean = 0.0, prefill_ms_spread = 0.0;
    double decode_ms_mean = 0.0, decode_ms_spread = 0.0;
    std::vector<std::vector<float>> positions;   // positions from the last repeat (drift baseline)
};

static RepeatStats measure_repeat(engine::cpu::LlamaModel& m, const std::vector<std::int32_t>& ids, std::size_t decode, std::size_t repeats) {
    RepeatStats s;
    std::vector<double> prefill_times, decode_times;
    for (std::size_t r = 0; r < repeats; ++r) {
        m.reset();
        auto mm = measure(m, ids, decode);
        prefill_times.push_back(mm.prefill_ms);
        decode_times.push_back(mm.decode_ms);
        s.positions = mm.positions;   // positions from the last repeat (deterministic)
    }
    s.repeats = repeats;
    auto mean_spread = [&](const std::vector<double>& v, double& mean, double& spread) {
        if (v.empty()) { mean = 0.0; spread = 0.0; return; }
        double sum = 0.0; for (double x : v) sum += x;
        mean = sum / double(v.size());
        double mn = *std::min_element(v.begin(), v.end()), mx = *std::max_element(v.begin(), v.end());
        spread = mx - mn;
    };
    mean_spread(prefill_times, s.prefill_ms_mean, s.prefill_ms_spread);
    mean_spread(decode_times, s.decode_ms_mean, s.decode_ms_spread);
    return s;
}

// V-read reduction through the engine op (not duplicated logic): for a
// deterministic synthetic KV/query pattern, count the number of rolling-window
// tokens whose V is accumulated (scores[t] > 0), sinks pinned. The total is
// "exact" reads; margins report kept reads.
static void v_read_reduction(std::size_t total, std::size_t sinks, std::size_t window, std::size_t width, double margin, std::size_t* kept, std::size_t* exact) {
    // Deterministic synthetic pattern: per-token score spread is widened with
    // a t-dependent amplitude so the pruning margin actually drops tokens
    // (constant-query noise yields a ~0.005 spread and keeps everything).
    std::vector<float> query(width), keys(total * width), values(total * width);
    for (std::size_t i = 0; i < width; ++i) query[i] = float(int(i % 7) - 3);
    for (std::size_t t = 0; t < total; ++t) {
        const double amp = 1.2 + 4.0 * double((t * 17 + 5) % 13) / 13.0;
        const double phase = 0.53 * double(t);
        for (std::size_t i = 0; i < width; ++i) {
            const float v = amp * std::sin(phase + 0.09 * double(i));
            keys[t * width + i] = v; values[t * width + i] = v * 1.7f;
        }
    }
    std::vector<double> scores(total + width, 0.0);
    std::vector<float> out(width, 0.0f);
    // exact: v_prune=false (no margin). Compare kept-count against total sinks+rolling.
    std::size_t kept_exact = 0;
    bool ok_exact = engine::cpu::attention_windowed(query.data(), keys.data(), values.data(), out.data(), scores.data(),
                          total, sinks, window, width, width, false, 0.0);
    if (ok_exact) {
        const auto roll_lo = (total > window) ? total - window : 0;
        for (auto t = std::size_t(0); t < std::min(sinks, total); ++t)
            if (scores[t] > 0.0) ++kept_exact;
        for (auto t = std::max(sinks, roll_lo); t < total; ++t)
            if (scores[t] > 0.0) ++kept_exact;
    }
    std::size_t kept_m = kept_exact;
    if (margin > 0.0) {
        kept_m = 0;
        if (engine::cpu::attention_windowed(query.data(), keys.data(), values.data(), out.data(), scores.data(),
                              total, sinks, window, width, width, true, margin)) {
            const auto roll_lo = (total > window) ? total - window : 0;
            for (auto t = std::size_t(0); t < std::min(sinks, total); ++t)
                if (scores[t] > 0.0) ++kept_m;
            for (auto t = std::max(sinks, roll_lo); t < total; ++t)
                if (scores[t] > 0.0) ++kept_m;
        }
    }
    *kept = kept_m; *exact = kept_exact;
}

static std::vector<std::int32_t> make_ids(std::size_t n, std::int32_t vocab_size) {
    std::vector<std::int32_t> ids(n);
    int mod = std::max(vocab_size - 1, 1);
    for (std::size_t i = 0; i < n; ++i) ids[i] = 1 + int((i * 131 + 17) % mod);
    return ids;
}

struct Cli {
    std::string model_path;
    std::vector<double> margins{1.0};
    std::size_t max_tokens = 16, decode_tokens = 4, threads = 2, repeats = 3;
    std::uint64_t working_set_bytes = 256ull << 20;  // fits this sandbox; tinyllama needs ~334 MB
};

static Cli parse(int argc, char** argv) {
    Cli cli;
    if (argc < 2) throw std::invalid_argument(
        "usage: v_prune_margin_bench MODEL.gguf [--margins 0.5,1.0,2.0] [--max-tokens N]\n"
        "                                   [--decode N] [--threads N] [--working-set MB] [--repeats N]");
    cli.model_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto eat = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string(name) + " needs a value");
            return argv[++i];
        };
        if (arg == "--margins") {
            cli.margins.clear();
            std::string s = eat("--margins");
            std::string item;
            for (char ch : s) {
                if (ch == ',') { if (!item.empty()) cli.margins.push_back(std::stod(item)); item.clear(); }
                else item.push_back(ch);
            }
            if (!item.empty()) cli.margins.push_back(std::stod(item));
        } else if (arg == "--max-tokens") cli.max_tokens = std::stoul(eat("--max-tokens"));
        else if (arg == "--decode") cli.decode_tokens = std::stoul(eat("--decode"));
        else if (arg == "--threads") cli.threads = std::stoul(eat("--threads"));
        else if (arg == "--working-set") cli.working_set_bytes = std::stoull(eat("--working-set")) << 20;
        else if (arg == "--repeats") cli.repeats = std::stoul(eat("--repeats"));
        else throw std::invalid_argument("unknown argument: " + arg);
    }
    if (cli.margins.empty()) throw std::invalid_argument("at least one margin required");
    return cli;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto cli = parse(argc, argv);
        const auto cpu = cpu_name();
        const auto head = git_head();
        const auto context = cli.max_tokens + cli.decode_tokens + 4;

        // One model instance, reconfigured per measurement — reload-free and
        // the whole measurement stays inside a single memory budget.
        engine::cpu::LlamaModel model(cli.model_path, context, cli.working_set_bytes);
        model.set_threads(cli.threads);
        auto ids = make_ids(cli.max_tokens, int(model.vocab_size()));
        const auto context_window = context;  // window >= context → exact pipeline

        // Baseline (default-exact): windowed mode disabled, V-pruning disabled.
        model.reset();
        model.set_windowed_sink_attention(0, 0);
        model.set_v_prune_margin(0.0f);
        auto baseline = measure_repeat(model, ids, cli.decode_tokens, cli.repeats);
        auto ref = baseline.positions;

        std::cout << "=== V-pruning margin measurement (default-exact vs windowed+margin) ===\n";
        std::cout << "machine_cpu=" << cpu << "\n";
        std::cout << "git_head=" << head << "\n";
        std::cout << "model=" << cli.model_path << "\n";
        std::cout << "counts: prefill=" << cli.max_tokens << " decode=" << cli.decode_tokens
                  << " threads=" << cli.threads << " working_set=" << cli.working_set_bytes
                  << " context=" << context << " repeats=" << cli.repeats
                  << " (window>=context: windowed pipeline is exact; ONLY V-pruning varies)\n\n";
        std::cout << "margin | KL(ref->flag) | argmax_identity | argmax_matches/total | max|delta| | prefill_max|delta| | positions\n";
        std::cout << "--------+-----------------+-----------------+----------------------+------------+------------------+----------\n";
        std::cout << std::setw(6) << "base" << " |  (baseline)  |  (exact windowed) |  (no flag)  |  (exact) | 0.0 | " << ref.size() << "\n";
        struct MarginRow { double margin; std::size_t kept; std::size_t exact; RepeatStats repeat; };
        std::vector<MarginRow> rows;
        for (double margin : cli.margins) {
            model.reset();
            model.set_windowed_sink_attention(context_window, 4);
            model.set_v_prune_margin(float(margin));
            auto flag_repeat = measure_repeat(model, ids, cli.decode_tokens, cli.repeats);
            auto flag = flag_repeat.positions;
            double kl = 0.0, worst = 0.0, prefill_delta = 0.0;
            std::uint64_t matches = 0, total = 0;
            for (std::size_t i = 0; i < flag.size(); ++i) {
                kl += forward_kl(softmax(ref[i]), softmax(flag[i]));
                worst = std::max(worst, max_abs_delta(ref[i], flag[i]));
                if (i == 0) prefill_delta = max_abs_delta(ref[i], flag[i]);  // prefill never prunes
                if (argmax_of(ref[i]) == argmax_of(flag[i])) ++matches;
                ++total;
            }
            kl /= double(std::max<std::size_t>(1, flag.size()));
            double argmax_id = total ? double(matches) / double(total) : 1.0;
            std::cout << std::setw(6) << margin << " | " << std::setw(15) << kl << " | "
                      << std::setw(15) << argmax_id << " | " << matches << "/" << total
                      << " | " << std::setw(10) << worst << " | " << std::setw(16) << prefill_delta
                      << " | " << flag.size() << "\n";
            std::size_t kept = 0, exact = 0;
            v_read_reduction(context, 4, context, 128, margin, &kept, &exact);
            rows.push_back({margin, kept, exact, flag_repeat});
        }
        model.reset();
        std::cout << "\n=== Per-position detail (drift; NOT parity; position 0 = prefill) ===\n";
        std::cout << "pos | base_argmax | ";
        for (double margin : cli.margins) {
            std::ostringstream h; h << " margin=" << margin << " (match/KL)";
            std::cout << h.str() << " | ";
        }
        std::cout << "\n";
        for (std::size_t i = 0; i < ref.size(); ++i) {
            std::cout << std::setw(3) << i << " | " << std::setw(6) << argmax_of(ref[i]);
            for (const auto& r : rows) {
                if (r.repeat.positions.size() == ref.size()) {
                    const auto& fl = r.repeat.positions[i];
                    const bool match = argmax_of(ref[i]) == argmax_of(fl);
                    const double kl = forward_kl(softmax(ref[i]), softmax(fl));
                    std::cout << " | margin=" << r.margin << ":" << (match ? 1 : 0) << "/" << std::fixed << std::setprecision(5) << kl;
                } else {
                    std::cout << " | margin=" << r.margin << ":(n/a)";
                }
            }
            std::cout << "\n";
        }
        std::cout << "\nPrefill max|delta| must be 0.0: prefill never prunes (exact pipeline).\n";
        std::cout << "argmax_identity counts positions whose argmax matches the default-exact baseline;\n";
        std::cout << "this is NOT a parity claim — it is a drift measurement (approximation, decode-time).\n\n";

        std::cout << "=== Timing (noisy-box, 2 vCPU shared; small sample; mean over "
                  << cli.repeats << " repeats) ===\n";
        std::cout << "config | prefill ms (mean+/-spread) | decode ms (mean+/-spread) | prefill ms/tok | decode ms/tok\n";
        std::cout << "--------|----------------------------|----------------------------|--------------|--------------\n";
        auto drift_row = [&](const char* name, const RepeatStats& rs) {
            double pre_tok = double(rs.prefill_ms_mean) / double(std::max<std::size_t>(1, cli.max_tokens));
            double dec_tok = double(rs.decode_ms_mean) / double(std::max<std::size_t>(1, cli.decode_tokens));
            std::cout << std::left << std::setw(13) << name << " | "
                      << std::setw(16) << std::fixed << std::setprecision(2) << rs.prefill_ms_mean
                      << " +/-" << std::setprecision(2) << rs.prefill_ms_spread
                      << " | " << std::setw(16) << std::fixed << std::setprecision(2) << rs.decode_ms_mean
                      << " +/-" << std::setprecision(2) << rs.decode_ms_spread
                      << " | " << std::setw(12) << pre_tok
                      << " | " << std::setw(12) << dec_tok << "\n";
        };
        drift_row("baseline", baseline);
        for (auto& r : rows) {
            std::ostringstream name; name << "margin=" << r.margin;
            drift_row(name.str().c_str(), r.repeat);
        }

        std::cout << "\n=== V-read reduction (SYNTHETIC pattern, engine op, sinks=4 pinned, window=context) ===\n";
        std::cout << "margin | kept V reads | exact V reads | reduction%\n";
        std::cout << "--------|---------------|---------------|-----------\n";
        {
            std::size_t kept = 0, exact = 0;
            v_read_reduction(context, 4, context, 128, 0.0, &kept, &exact);
            std::cout << std::setw(6) << "none" << " | " << std::setw(13) << kept << " | "
                      << std::setw(13) << exact << " | " << std::setw(8) << "0.0%" << "\n";
        }
        for (const auto& r : rows) {
            double reduction = r.exact ? 100.0 * (1.0 - double(r.kept) / double(r.exact)) : 0.0;
            std::cout << std::setw(6) << r.margin << " | " << std::setw(13) << r.kept << " | "
                      << std::setw(13) << r.exact << " | " << std::setw(7) << std::fixed << std::setprecision(1) << reduction << "%\n";
        }
        std::cout << "\nV-read counts are the number of kept rolling-window tokens (sinks never \n";
        std::cout << "pruned) reported by the engine's own attention_windowed op call inside this \n";
        std::cout << "synthetic-pattern demo. They are NOT measured from the live model — the engine \n";
        std::cout << "does not expose a per-decode-step kept-count for the live model.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "v_prune_margin_bench: " << e.what() << '\n';
        return 1;
    }
}

// V-pruning margin measurement (evidence, not a gate).
//
// Baseline: default-exact (no flags set). Flag: windowed sink attention with
// margin m. window >= context so the windowed pipeline is exact; the ONLY
// approximation introduced by the flag is the decode-time V-pruning threshold.
//
// Reports per margin: forward KL(ref -> flag), argmax identity, max |delta|.
// Prefill outputs must match (prefill never prunes) — measured and printed.
//
// Usage:
//   v_prune_margin_bench MODEL.gguf [--margins 0.5,1.0,2.0] [--max-tokens N]
//                                   [--decode N] [--threads N] [--working-set MB]
//
// Exit codes: 0 success, 1 measurement/usage error.

#include "engine/llama_model.h"
#include <algorithm>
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
};

static Measured measure(engine::cpu::LlamaModel& m, const std::vector<std::int32_t>& ids, std::size_t decode) {
    Measured out;
    out.positions.push_back(m.prefill(ids));
    int mod = std::max(int(m.vocab_size()) - 1, 1);
    for (std::size_t d = 0; d < decode; ++d)
        out.positions.push_back(m.decode(1 + int((d * 71 + 23) % mod)));
    return out;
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
    std::size_t max_tokens = 16, decode_tokens = 4, threads = 2;
    std::uint64_t working_set_bytes = 256ull << 20;  // fits this sandbox; tinyllama needs ~334 MB
};

static Cli parse(int argc, char** argv) {
    Cli cli;
    if (argc < 2) throw std::invalid_argument(
        "usage: v_prune_margin_bench MODEL.gguf [--margins 0.5,1.0,2.0] [--max-tokens N]\n"
        "                                   [--decode N] [--threads N] [--working-set MB]");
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

        engine::cpu::LlamaModel probe(cli.model_path, context, cli.working_set_bytes);
        const auto vocab = probe.vocab_size();
        auto ids = make_ids(cli.max_tokens, int(vocab));

        engine::cpu::LlamaModel baseline(cli.model_path, context, cli.working_set_bytes);
        baseline.set_threads(cli.threads);
        auto ref = measure(baseline, ids, cli.decode_tokens).positions;

        std::cout << "=== V-pruning margin measurement (default-exact vs windowed+margin) ===\n";
        std::cout << "machine_cpu=" << cpu << "\n";
        std::cout << "git_head=" << head << "\n";
        std::cout << "model=" << cli.model_path << "\n";
        std::cout << "counts: prefill=" << cli.max_tokens << " decode=" << cli.decode_tokens
                  << " threads=" << cli.threads << " working_set=" << cli.working_set_bytes
                  << " context=" << context << " (window>=context: windowed pipeline is exact; ONLY V-pruning varies)\n\n";
        std::cout << "margin | KL(ref->flag) | argmax_identity | argmax_matches/total | max|delta| | prefill_max|delta| | positions\n";
        std::cout << "--------+-----------------+-----------------+----------------------+------------+------------------+----------\n";
        for (double margin : cli.margins) {
            engine::cpu::LlamaModel flag_model(cli.model_path, context, cli.working_set_bytes);
            flag_model.set_threads(cli.threads);
            flag_model.set_windowed_sink_attention(context, 4);
            flag_model.set_v_prune_margin(float(margin));
            auto flag = measure(flag_model, ids, cli.decode_tokens).positions;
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
        }
        std::cout << "\nPrefill max|delta| must be 0.0: prefill never prunes (exact pipeline).\n";
        std::cout << "argmax_identity counts positions whose argmax matches the default-exact baseline;\n";
        std::cout << "this is NOT a parity claim — it is a drift measurement (approximation, decode-time).\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "v_prune_margin_bench: " << e.what() << '\n';
        return 1;
    }
}

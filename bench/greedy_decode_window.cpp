// Engine-only greedy decode bench: selects the windowed sink-attention pipeline
// (and optional V-pruning margin), prints the generated token IDs, and reports
// decode time. Tokens are fed deterministically (same pattern as the margin
// bench); no tokenizer is involved, so this works on any GGUF the engine can
// load — including Qwen, whose native chat/tokenizer chat path is NOT wired
// here (see docs/evidence/run107 and the report).
//
// Usage:
//   greedy_decode_window MODEL.gguf [--prompt N] [--max-new N] [--threads N]
//                                   [--working-set MB] [--window N] [--sinks N]
//                                   [--prune-margin F] [--out FILE]
//
// --window 0 (default) disables the windowed pipeline (default exact);
// --window W>0 selects windowed sink attention with W >= context_window.
// --sinks N (default 4) pins N sink tokens; --prune-margin F (default 0 =
// no V-pruning) drops rolling-window tokens below the running max by more
// than F before softmax. Prefill is never pruned.
//
// Exit codes: 0 success, 1 measurement/usage error.

#include "engine/llama_model.h"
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

struct Cli {
    std::string model_path;
    std::size_t prompt = 16;
    std::size_t max_new = 16;
    std::size_t threads = 2;
    std::uint64_t working_set_bytes = 400ull << 20;
    std::size_t window = 0;   // 0 = default pipeline
    std::size_t sinks = 4;
    float margin = 0.0f;
    std::string out_path;      // optional; also prints
};

static Cli parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("usage: greedy_decode_window MODEL [--prompt N] [--max-new N] [--threads N] [--working-set MB] [--window N] [--sinks N] [--prune-margin F] [--out FILE]");
    Cli cli; cli.model_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string(flag) + " needs a value");
            return argv[++i];
        };
        if (arg == "--prompt") cli.prompt = std::stoull(need("--prompt"));
        else if (arg == "--max-new") cli.max_new = std::stoull(need("--max-new"));
        else if (arg == "--threads") cli.threads = std::stoull(need("--threads"));
        else if (arg == "--working-set") cli.working_set_bytes = std::stoull(need("--working-set")) << 20;
        else if (arg == "--window") cli.window = std::stoull(need("--window"));
        else if (arg == "--sinks") cli.sinks = std::stoull(need("--sinks"));
        else if (arg == "--prune-margin") cli.margin = std::stof(need("--prune-margin"));
        else if (arg == "--out") cli.out_path = need("--out");
        else throw std::invalid_argument("unknown flag: " + arg);
    }
    if (cli.window != 0 && (cli.window < 2 || cli.sinks < 1 || cli.sinks >= cli.window))
        throw std::invalid_argument("invalid --window/--sinks (sinks must be in [1, window))");
    const auto context = cli.prompt + cli.max_new + 4;
    if (cli.window != 0 && cli.window > context)
        throw std::invalid_argument("--window (" + std::to_string(cli.window) + ") exceeds context (" + std::to_string(context) + "); raise --max-new or lower --window");
    if (!std::isfinite(cli.margin) || cli.margin < 0.0f)
        throw std::invalid_argument("invalid --prune-margin");
    if (cli.window == 0 && cli.margin > 0.0f)
        throw std::invalid_argument("--prune-margin has no effect with window=0 (the default pipeline never V-prunes); set --window");
    if (cli.prompt < 1) throw std::invalid_argument("--prompt must be >= 1");
    return cli;
}

static std::vector<std::int32_t> make_prompt(std::size_t n, std::int32_t vocab) {
    std::vector<std::int32_t> ids(n);
    int mod = std::max(vocab - 1, 1);
    for (std::size_t i = 0; i < n; ++i) ids[i] = 1 + int((i * 131 + 17) % mod);
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto cli = parse(argc, argv);
        auto cpu = cpu_name();
        auto head = git_head();
        const auto context = cli.prompt + cli.max_new + 4;

        engine::cpu::LlamaModel model(cli.model_path, context, cli.working_set_bytes);
        model.set_threads(cli.threads);

        std::string mode = "default (windowed off, pruning off)";
        if (cli.window > 0) {
            model.set_windowed_sink_attention(cli.window, cli.sinks);
            mode = "windowed (window=" + std::to_string(cli.window) + ", sinks=" + std::to_string(cli.sinks) + ")";
        }
        if (cli.margin > 0.0f) {
            model.set_v_prune_margin(cli.margin);
            mode += " + V-pruning margin=" + std::to_string(cli.margin);
        }

        auto prompt = make_prompt(cli.prompt, int(model.vocab_size()));
        auto t0 = std::chrono::steady_clock::now();
        auto logits = model.prefill(prompt);
        auto t1 = std::chrono::steady_clock::now();
        double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<std::int32_t> generated;
        double decode_ms = 0.0;
        for (std::size_t i = 0; i < cli.max_new; ++i) {
            const auto token = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            generated.push_back(token);
            auto t2 = std::chrono::steady_clock::now();
            logits = model.decode(token);
            auto t3 = std::chrono::steady_clock::now();
            decode_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        }

        std::ostringstream out;
        out << "=== Engine-only greedy decode (deterministic) ===\n";
        out << "machine_cpu=" << cpu << "\n";
        out << "git_head=" << head << "\n";
        out << "model=" << cli.model_path << "\n";
        out << "pipeline=" << mode << "\n";
        out << "prompt_tokens=" << cli.prompt << " generated=" << generated.size()
            << " context=" << context << " working_set=" << cli.working_set_bytes
            << " repeats=1 threads=" << cli.threads << "\n";
        out << "tokens=";
        for (std::int32_t id : generated) out << id << " ";
        out << "\n";
        out << "prefill_time_ms=" << std::fixed << std::setprecision(2) << prefill_ms
            << " (" << std::setprecision(3) << (prefill_ms / double(std::max<std::size_t>(1, cli.prompt))) << " ms/tok)\n";
        out << "decode_time_ms=" << std::fixed << std::setprecision(2) << decode_ms
            << " (" << std::setprecision(3) << (decode_ms / double(std::max<std::size_t>(1, generated.size()))) << " ms/tok)\n";
        out << "note: tokens are deterministic synthetic IDs from the model's own GGUF vocab\n"
                "(NOT a chat prompt). Qwen chat tokenizer is reachable-but-unsupported in this\n"
                "path: real-prompt generation is not possible without the llama.cpp Qwen chat\n"
                "tokenizer, which is not present. This bench prints token IDs, not text.\n";
        std::cout << out.str();
        if (!cli.out_path.empty()) {
            std::ofstream file(cli.out_path);
            if (!file) throw std::runtime_error("cannot open --out file");
            file << out.str();
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "greedy_decode_window: " << e.what() << '\n';
        return 1;
    }
}

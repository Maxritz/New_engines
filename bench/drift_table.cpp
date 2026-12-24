// Per-flag drift table builder (independent, evidence-gated).
//
// Measures the output drift of approximation/scheduler flags vs the default
// exact baseline on the same model, same machine, same token sequence. For
// each flag it reports:
//   - forward KL (ref -> flag), averaged over positions
//   - argmax identity rate (fraction of positions whose argmax matches)
//   - max |delta logits| (worst position)
//   - the number of positions measured
//
// Named here: machine fingerprint, model path + SHA-256, sample counts,
// and the per-flag semantics. Token identity is never presented as logit
// equality; this tool is a measurement tool, not a claim of parity. See
// docs/DRIFT_TABLE_POLICY.md for definitions and gating rules.
//
// Usage:
//   drift_table MODEL.gguf [--max-tokens N] [--decode N] [--threads N]
//                          [--flags a,b,c] [--out file.json] [--self-test]
//
// Exit codes: 0 success, 1 measurement/usage error, 2 usage error.
//
// --self-test runs the measurement math on a synthetic, hand-computed pair
// and prints PROVEN self-test output. It is NOT a model measurement.
//
// No Veltra kernels, formats, or numbers are used.

#include "engine/llama_model.h"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

namespace {

// ---------------- SHA-256 (FIPS 180-4, no external library) ----------------
class Sha256 {
  static constexpr std::uint32_t K[64] = {
      0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
      0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
      0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
      0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
      0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0ab9,0x81c2c92e,0x92722c85,
      0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
      0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5ab0a9dc,0x6779b200,
      0x8f4d7426,0x9bdc06a7,0x9fc7af59,0xae3d0d5c,0xbef5c793,0x676c0e93,0x996a9157};
  std::uint32_t h_[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  std::uint64_t len_ = 0;
  std::uint8_t buf_[64]{}; std::size_t buflen_ = 0;
  static std::uint32_t rotr(std::uint32_t x, std::uint32_t n) { return (x >> n) | (x << (32 - n)); }
  void block(const std::uint8_t* p) {
    std::uint32_t w[64];
    for (std::size_t i = 0; i < 16; ++i) w[i] = (std::uint32_t(p[i*4]) << 24) | (std::uint32_t(p[i*4+1]) << 16) | (std::uint32_t(p[i*4+2]) << 8) | p[i*4+3];
    for (std::size_t i = 16; i < 64; ++i) w[i] = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3)
                                                   + w[i-2] + rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
    std::uint32_t a=h_[0],b=h_[1],c=h_[2],d=h_[3],e=h_[4],f=h_[5],g=h_[6],hh=h_[7];
    for (std::size_t i = 0; i < 64; ++i) {
      std::uint32_t S1 = rotr(e,6)^rotr(e,11)^rotr(e,25);
      std::uint32_t ch = (e & f) ^ (~e & g);
      std::uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      std::uint32_t S0 = rotr(a,2)^rotr(a,13)^rotr(a,22);
      std::uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      std::uint32_t t2 = S0 + mj;
      hh=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    h_[0]^=a;h_[1]^=b;h_[2]^=c;h_[3]^=d;h_[4]^=e;h_[5]^=f;h_[6]^=g;h_[7]^=hh;
  }
public:
  void update(const std::uint8_t* p, std::size_t n) {
    len_ += n;
    while (n > 0) {
      if (buflen_ == 64) { block(buf_); buflen_ = 0; }
      std::size_t need = 64 - buflen_;
      std::size_t take = (n < need) ? n : need;
      std::memcpy(buf_ + buflen_, p, take);
      buflen_ += take; p += take; n -= take;
    }
  }
  std::string final() {
    uint8_t pad = 0x80;
    update(&pad, 1);
    auto zero = std::uint8_t{0};
    while (buflen_ != 56) update(&zero, 1);
    std::uint8_t len_bytes[8];
    for (std::size_t i = 0; i < 8; ++i) len_bytes[i] = std::uint8_t((len_ >> (56 - 8*i)) & 0xff);
    update(len_bytes, 8);
    std::ostringstream out;
    for (std::uint32_t x : h_) {
        char buf[9];
        std::snprintf(buf, sizeof(buf), "%08x", x);
        out << buf;
    }
    return out.str();
  }
};

static std::string sha256_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return "n/a";
  Sha256 sha;
  char buf[1 << 16];
  for (;;) {
    in.read(buf, sizeof(buf));
    auto got = in.gcount();
    if (got <= 0) break;
    sha.update(reinterpret_cast<const std::uint8_t*>(buf), std::size_t(got));
  }
  return sha.final();
}

// ---------------- Machine fingerprint ----------------
static std::string cpu_name() {
  std::ifstream in("/proc/cpuinfo");
  std::string line;
  while (std::getline(in, line))
    if (line.rfind("model name", 0) == 0)
      return line.substr(line.find(':') + 1);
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

// ---------------- Math ----------------
static std::vector<float> softmax(const std::vector<float>& logits) {
  if (logits.empty()) return {};
  std::vector<float> p(logits.size(), 0.f);
  float m = *std::max_element(logits.begin(), logits.end());
  double denom = 0.0;
  for (float x : logits) denom += std::exp(double(x - m));
  const double floor = 1e-30;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    double v = std::exp(double(logits[i] - m)) / denom;
    p[i] = float(v < floor ? floor : v);
  }
  double sum = 0.0;
  for (float x : p) sum += x;
  for (std::size_t i = 0; i < p.size(); ++i) p[i] = float(double(p[i]) / sum);
  return p;
}

// Forward KL: sum_y ref[y] * ln(ref[y] / flag[y]). Both sides floored at 1e-30.
static double forward_kl(const std::vector<float>& ref, const std::vector<float>& flag) {
  if (ref.size() != flag.size()) return std::numeric_limits<double>::infinity();
  double kl = 0.0;
  auto clamp = [](float x) { return std::max(x, 1e-30f); };
  for (std::size_t i = 0; i < ref.size(); ++i) {
    double r = clamp(ref[i]), f = clamp(flag[i]);
    if (r > 0.0 && f > 0.0) kl += r * std::log(r / f);
  }
  return kl;
}

static int argmax_of(const std::vector<float>& v) {
  int best = -1; float bestv = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < v.size(); ++i)
    if (v[i] > bestv) { bestv = v[i]; best = int(i); }
  return best;
}

static double max_abs_delta(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, double(std::abs(a[i] - b[i])));
  return m;
}

// ---------------- Flag registry ----------------
struct FlagSpec {
  const char* description;
  // Honors support reporting: several setters return bool (false = unsupported).
  // The caller invokes the real setter and records false as unsupported.
  std::string (*set)(engine::cpu::LlamaModel& model);
};

static std::string set_fused_qkv(engine::cpu::LlamaModel& m)            { m.set_fused_qkv(true);            return "ok"; }
static std::string set_fused_ffn(engine::cpu::LlamaModel& m)            { m.set_fused_ffn(true);            return "ok"; }
static std::string set_short_prefill_parallel(engine::cpu::LlamaModel& m) { m.set_short_prefill_parallel(true); return "ok"; }
static std::string set_decode_ffn_parallel(engine::cpu::LlamaModel& m)  { m.set_decode_ffn_parallel(true);    return "ok"; }
static std::string set_q4k_scale_cache(engine::cpu::LlamaModel& m)      { m.set_q4k_scale_cache(true);       return "ok"; }
static std::string set_packed_head_four(engine::cpu::LlamaModel& m)     { m.set_packed_head_four(true);      return "ok"; }
static std::string set_split_history_attention(engine::cpu::LlamaModel& m) { m.set_split_history_attention(true); return "ok"; }
static std::string set_q8_activations(engine::cpu::LlamaModel& m)       { m.set_q8_activations(true);        return "ok"; }
static std::string set_ggml_q8_activations(engine::cpu::LlamaModel& m)  { m.set_ggml_q8_activations(true);   return "ok"; }
static std::string set_ggml_q8_head(engine::cpu::LlamaModel& m)         { m.set_ggml_q8_head(true);         return "ok"; }
static std::string set_packed_q8_head(engine::cpu::LlamaModel& m)       { return m.set_packed_q8_head(true) ? "ok" : "unsupported:false"; }
static std::string set_integer_q8_head(engine::cpu::LlamaModel& m)      { return m.set_integer_q8_head(true) ? "ok" : "unsupported:false"; }
static std::string set_integer_q5_attention(engine::cpu::LlamaModel& m) { return m.set_integer_q5_attention(true) ? "ok" : "unsupported:false"; }
static std::string set_integer_iq4_qkv(engine::cpu::LlamaModel& m)      { return m.set_integer_iq4_qkv(true) ? "ok" : "unsupported:false"; }
static std::string set_integer_iq4_ffn(engine::cpu::LlamaModel& m)      { return m.set_integer_iq4_ffn(true) ? "ok" : "unsupported:false"; }

static const std::map<std::string, FlagSpec> FLAG_REGISTRY = {
    {"fused_qkv",              {"Fused Q/K/V scheduling (scheduler; output may differ slightly from sequential)", set_fused_qkv}},
    {"fused_ffn",               {"Fused gate/up scheduling + SiLU during prefill (scheduler)", set_fused_ffn}},
    {"short_prefill_parallel",  {"Experimental 2-thread scheduling for 8 prefill tokens", set_short_prefill_parallel}},
    {"decode_ffn_parallel",     {"Shared pool dispatch across gate/up rows during decode", set_decode_ffn_parallel}},
    {"q4k_scale_cache",         {"Q4_K/Q8_K block scale reuse for FFN down", set_q4k_scale_cache}},
    {"packed_head_four",        {"Four-chain packed head dot product; ROUNDING MAY DIFFER", set_packed_head_four}},
    {"split_history_attention", {"Split decode-history partitioning (default off)", set_split_history_attention}},
    {"q8_activations",          {"Approximate Q8 activations for supported quantized weights (APPROXIMATION)", set_q8_activations}},
    {"ggml_q8_activations",     {"ggml Q8_0/Q8_1/Q8_K quantization for supported types (APPROXIMATION)", set_ggml_q8_activations}},
    {"ggml_q8_head",            {"Disable quantized activations for head, retain packed FP32 head", set_ggml_q8_head}},
    {"packed_q8_head",          {"Cache a second Q8_0 head layout for FP32 activations (memory extra)", set_packed_q8_head}},
    {"integer_q8_head",         {"Additional packed Q8_0 head layout for integer activation dots", set_integer_q8_head}},
    {"integer_q5_attention",    {"Expanded Q5_0 V/output weights for Q8 activations (memory extra)", set_integer_q5_attention}},
    {"integer_iq4_qkv",         {"Expanded IQ4_NL Q/K/V weights for Q8 activations (memory extra)", set_integer_iq4_qkv}},
    {"integer_iq4_ffn",         {"Expanded IQ4_NL gate/up weights for Q8 activations (memory extra)", set_integer_iq4_ffn}},
};

// ---------------- CLI ----------------
struct Cli {
    std::string model_path;
    std::size_t max_tokens = 16;
    std::size_t decode_tokens = 4;
    std::size_t threads = 2;
    std::vector<std::string> flags;  // empty = all known flags
    std::string out_path;
    bool self_test = false;
};

static Cli parse(int argc, char** argv) {
    Cli cli;
    // --self-test may appear as the first argument and needs no model.
    int start = 1;
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        cli.self_test = true;
        start = 2;
    } else {
        if (argc < 2) throw std::invalid_argument("usage: drift_table MODEL.gguf [options]\n"
                                              "  --self-test          run measurement math on synthetic data (PROVEN)\n"
                                              "  --flags a,b,c        restrict to these flags (default: all)\n"
                                              "  --max-tokens N       prefill token count (default 16)\n"
                                              "  --decode N           decode token count (default 4)\n"
                                              "  --threads N          threads (default 2)\n"
                                              "  --out FILE           write JSON report to FILE (default: none)");
        cli.model_path = argv[1];
        start = 2;
    }
    for (int i = start; i < argc; ++i) {
        std::string arg = argv[i];
        auto eat = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string(name) + " needs a value");
            return argv[++i];
        };
        if (arg == "--self-test") cli.self_test = true;
        else if (arg == "--flags") {
            std::string s = eat("--flags");
            std::string item;
            for (char ch : s) {
                if (ch == ',') { if (!item.empty()) cli.flags.push_back(item); item.clear(); }
                else item.push_back(ch);
            }
            if (!item.empty()) cli.flags.push_back(item);
        } else if (arg == "--max-tokens") cli.max_tokens = std::stoul(eat("--max-tokens"));
        else if (arg == "--decode") cli.decode_tokens = std::stoul(eat("--decode"));
        else if (arg == "--threads") cli.threads = std::stoul(eat("--threads"));
        else if (arg == "--out") cli.out_path = eat("--out");
        else throw std::invalid_argument("unknown argument: " + arg);
    }
    if (cli.flags.empty())
        for (const auto& kv : FLAG_REGISTRY) cli.flags.push_back(kv.first);
    for (const auto& f : cli.flags)
        if (FLAG_REGISTRY.find(f) == FLAG_REGISTRY.end())
            throw std::invalid_argument("unknown flag: " + f);
    return cli;
}

// ---------------- Measurement ----------------
// Deterministic token sequence: 1 + (i*131 + 17) % (vocab-1), all flags share it.
static std::vector<std::int32_t> make_ids(std::size_t n, std::int32_t vocab_size) {
    std::vector<std::int32_t> ids(n);
    int mod = std::max(vocab_size - 1, 1);
    for (std::size_t i = 0; i < n; ++i) ids[i] = 1 + int((i * 131 + 17) % mod);
    return ids;
}

struct SequenceMeasurement {
    // Position-major logits: [0] = prefill last-token logits, [1:] = decoded positions.
    std::vector<std::vector<float>> positions;
};

static SequenceMeasurement measure(engine::cpu::LlamaModel& m,
                                   const std::vector<std::int32_t>& ids,
                                   std::size_t decode) {
    SequenceMeasurement out;
    auto prefill_logits = m.prefill(ids);
    out.positions.push_back(prefill_logits);
    int mod = std::max(int(m.vocab_size()) - 1, 1);
    for (std::size_t d = 0; d < decode; ++d) {
        auto logits = m.decode(1 + int((d * 71 + 23) % mod));
        out.positions.push_back(logits);
    }
    return out;
}

static double avg_kl(const std::vector<std::vector<float>>& ref, const std::vector<std::vector<float>>& flag) {
    std::size_t n = std::min(ref.size(), flag.size());
    if (n == 0) return 0.0;
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += forward_kl(softmax(ref[i]), softmax(flag[i]));
    }
    return sum / double(n);
}

static double argmax_identity_rate(const std::vector<std::vector<float>>& ref,
                                   const std::vector<std::vector<float>>& flag,
                                   std::uint64_t& matches, std::uint64_t& total) {
    std::size_t n = std::min(ref.size(), flag.size());
    matches = 0; total = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (ref[i].empty() || flag[i].empty()) continue;
        ++total;
        if (argmax_of(ref[i]) == argmax_of(flag[i])) ++matches;
    }
    return total ? double(matches) / double(total) : 1.0;
}

static double worst_delta(const std::vector<std::vector<float>>& ref,
                          const std::vector<std::vector<float>>& flag) {
    std::size_t n = std::min(ref.size(), flag.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, max_abs_delta(ref[i], flag[i]));
    return worst;
}

// ---------------- Self-test ----------------
static int self_test() {
    std::vector<float> ref_logits          = {0.10f, 0.20f, 0.30f, 0.40f, 0.50f};
    std::vector<float> identical_logits   = ref_logits;
    std::vector<float> perturbed_logits   = {0.10f, 0.20f, 0.30f + 5.0f, 0.40f, 0.50f};

    double kl_identical  = forward_kl(softmax(ref_logits), softmax(identical_logits));
    double kl_perturbed  = forward_kl(softmax(ref_logits), softmax(perturbed_logits));
    double max_identical = max_abs_delta(identical_logits, ref_logits);
    double max_perturbed = max_abs_delta(perturbed_logits, ref_logits);
    int ident_argmax = argmax_of(identical_logits);
    int pert_argmax  = argmax_of(perturbed_logits);
    int ref_argmax   = argmax_of(ref_logits);

    bool pass = true;
    if (kl_identical > 1e-12) { std::cerr << "self-test FAILED: identical distributions -> KL=0 expected, got " << kl_identical << '\n'; pass = false; }
    if (max_identical != 0.0) { std::cerr << "self-test FAILED: identical logits -> max delta 0 expected\n"; pass = false; }
    if (ident_argmax != ref_argmax) { std::cerr << "self-test FAILED: identical argmax expected\n"; pass = false; }
    if (!(kl_perturbed > 1e-6)) { std::cerr << "self-test FAILED: perturbed distribution -> KL>0 expected, got " << kl_perturbed << '\n'; pass = false; }
    if (max_perturbed != 5.0) { std::cerr << "self-test FAILED: perturbed -> max delta 5.0 expected, got " << max_perturbed << '\n'; pass = false; }

    std::cout << "=== SELF-TEST (synthetic measurement math, NOT a model measurement) ===\n";
    std::cout << "identical: kl=" << kl_identical << " max_abs_delta=" << max_identical
              << " argmax_match=" << (ident_argmax == ref_argmax ? "PASS" : "FAIL") << "\n";
    std::cout << "perturbed (+5.0 on one logit): kl=" << kl_perturbed
              << " max_abs_delta=" << max_perturbed
              << " argmax_match=" << (pert_argmax == ref_argmax ? "PASS" : "CHANGED") << "\n";
    std::cout << (pass ? "SELF-TEST PASS (measurement math plumbing proven)\n"
                       : "SELF-TEST FAIL\n");
    return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto cli = parse(argc, argv);
        if (cli.self_test) return self_test();

        const auto machine_cpu = cpu_name();
        const auto head = git_head();
        const auto model_sha = sha256_file(cli.model_path);
        const std::size_t context = cli.max_tokens + 4;
        const std::uint64_t max_weight_bytes = 4ull << 30;  // documented default; caller can wrap

        engine::cpu::LlamaModel probe(cli.model_path, context, max_weight_bytes);
        const auto vocab = probe.vocab_size();
        auto ids = make_ids(cli.max_tokens, int(vocab));

        // Baseline: default-exact (no flags set).
        engine::cpu::LlamaModel baseline(cli.model_path, context, max_weight_bytes);
        baseline.set_threads(cli.threads);
        auto ref = measure(baseline, ids, cli.decode_tokens).positions;

        struct Row {
            std::string flag, status, description;
            double kl_forward, argmax_identity_rate, max_delta;
            std::uint64_t argmax_matches, argmax_total, positions;
        };
        std::vector<Row> rows;

        for (const auto& flag : cli.flags) {
            const auto& spec = FLAG_REGISTRY.at(flag);
            engine::cpu::LlamaModel flag_model(cli.model_path, context, max_weight_bytes);
            flag_model.set_threads(cli.threads);
            std::string status = spec.set(flag_model);
            double kl = 0.0, argmax_identity = 1.0, max_delta = 0.0;
            std::uint64_t matches = 0, total = 0, positions = 0;
            if (status == "ok") {
                auto meas = measure(flag_model, ids, cli.decode_tokens).positions;
                positions = meas.size();
                kl = avg_kl(ref, meas);
                argmax_identity = argmax_identity_rate(ref, meas, matches, total);
                max_delta = worst_delta(ref, meas);
            }
            rows.push_back({flag, status, spec.description, kl, argmax_identity, max_delta, matches, total, positions});
        }

        std::cout << "=== drift table (default-exact vs each flag) ===\n";
        std::cout << "machine_cpu=" << machine_cpu << "\n";
        std::cout << "git_head=" << head << "\n";
        std::cout << "model=" << cli.model_path << "\n";
        std::cout << "model_sha256=" << model_sha << "\n";
        std::cout << "counts: prefill=" << cli.max_tokens << " decode=" << cli.decode_tokens
                  << " threads=" << cli.threads << "\n";
        std::cout << "vocabulary=" << vocab << " baseline_positions=" << ref.size() << "\n\n";
        std::cout << "flag                | status | KL(ref->flag)  | argmax-identity | max|delta|  | argmax match/total | positions\n";
        std::cout << "-------------------+--------+----------------+------------------+-----------+---------------------+----------\n";
        for (const auto& r : rows) {
            std::cout << std::left << std::setw(19) << r.flag << " | " << std::setw(10) << r.status
                      << " | " << std::setw(14) << r.kl_forward << " | " << std::setw(16) << r.argmax_identity_rate
                      << " | " << std::setw(9) << r.max_delta << " | " << r.argmax_matches << "/" << r.argmax_total
                      << " | " << r.positions << "\n";
        }

        if (!cli.out_path.empty()) {
            std::ofstream out(cli.out_path);
            out << "{\n  \"machine_cpu\": \"" << machine_cpu << "\",\n"
                   "  \"git_head\": \"" << head << "\",\n"
                   "  \"model\": \"" << cli.model_path << "\",\n"
                   "  \"model_sha256\": \"" << model_sha << "\",\n"
                   "  \"counts\": {\"prefill\": " << cli.max_tokens << ", \"decode\": " << cli.decode_tokens
                   << ", \"threads\": " << cli.threads << ", \"vocabulary\": " << vocab << "},\n"
                   "  \"flags\": [\n";
            bool first = true;
            for (const auto& r : rows) {
                if (!first) out << ",\n";
                first = false;
                out << "    {\"flag\": \"" << r.flag << "\", \"description\": \"" << r.description
                       << "\", \"status\": \"" << r.status << "\", \"kl_forward\": " << r.kl_forward
                       << ", \"argmax_identity_rate\": " << r.argmax_identity_rate
                       << ", \"max_delta\": " << r.max_delta
                       << ", \"argmax_matches\": " << r.argmax_matches
                       << ", \"argmax_total\": " << r.argmax_total
                       << ", \"positions\": " << r.positions << "}";
            }
            out << "\n  ]\n}\n";
            std::cout << "\nJSON written to " << cli.out_path << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "drift_table: " << e.what() << '\n';
        return (argc >= 2 && std::string(argv[1]) != "--self-test") ? 1 : 2;
    }
}

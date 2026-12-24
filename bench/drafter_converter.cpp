// Independent drafter artifact converter (docs/DRAFTER_ARTIFACT_SPEC.md).
//
// Builds a native MTP/EAGLE-3-style companion drafter artifact from a
// deterministic seeded spec. The converter is the schema owner: it computes
// the payload SHA-256 itself (never trusts a caller-provided hash).
//
// Usage:
//   drafter_converter [--width W] [--vocab V] [--max-draft N] [--seed S]
//                     [--out FILE] [--machine_fingerprint STR]
//
// Defaults are documented; the converter never invents a target model or
// real EAGLE/MTP weights. It converts deterministic synthetic weights —
// enough to exercise the artifact pipeline honestly.
//
// Exit codes: 0 success, 1 converter failure, 2 usage error.

#include "engine/drafter_artifact.h"
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Spec {
    std::uint32_t width = 64;
    std::uint32_t vocab = 512;
    std::uint32_t max_draft = 4;
    std::uint32_t seed = 1;
    std::string out = "drafter_artifact.ned";
    std::string machine_fingerprint = "";
};

static Spec parse(int argc, char** argv) {
    Spec s;
    if (argc < 2) throw std::invalid_argument("usage: drafter_converter [flags]");
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto eat = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string(name) + " needs a value");
            return argv[++i];
        };
        if (arg == "--width") s.width = std::stoul(eat("--width"));
        else if (arg == "--vocab") s.vocab = std::stoul(eat("--vocab"));
        else if (arg == "--max-draft") s.max_draft = std::stoul(eat("--max-draft"));
        else if (arg == "--seed") s.seed = std::stoul(eat("--seed"));
        else if (arg == "--out") s.out = eat("--out");
        else if (arg == "--machine-fingerprint") s.machine_fingerprint = eat("--machine-fingerprint");
        else if (arg == "--help" || arg == "-h") throw std::invalid_argument("usage: drafter_converter [--width W] [--vocab V] [--max-draft N] [--seed S] [--out FILE] [--machine-fingerprint STR]");
        else throw std::invalid_argument("unknown argument: " + arg);
    }
    if (s.width == 0 || s.vocab == 0 || s.max_draft == 0)
        throw std::invalid_argument("width, vocab and max_draft must be >= 1");
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto spec = parse(argc, argv);
        const std::uint32_t w = spec.width, v = spec.vocab;
        std::mt19937 gen(spec.seed);

        engine::cpu::DrafterArtifact a;
        a.width = w; a.vocab = v; a.layers = 1; a.max_draft = spec.max_draft;
        a.machine_fingerprint = spec.machine_fingerprint.empty()
                                ? engine::cpu::current_machine_fingerprint()
                                : spec.machine_fingerprint;
        // Deterministic weights scaled to plausible fp32 range.
        std::size_t n_hidden = std::size_t(v) * w;
        std::size_t n_recur = std::size_t(w) * w;
        std::size_t n_logits = std::size_t(v) * w;
        a.hidden_weights.resize(n_hidden);
        a.recurrent_weights.resize(n_recur);
        a.logits_weights.resize(n_logits);
        for (auto& x : a.hidden_weights)    x = float(int(gen() % 2001) - 1000) / 1024.f;
        for (auto& x : a.recurrent_weights) x = float(int(gen() % 2001) - 1000) / 1024.f;
        for (auto& x : a.logits_weights)    x = float(int(gen() % 2001) - 1000) / 1024.f;

        std::string validation_reason;
        if (!engine::cpu::validate_drafter_payload(a, validation_reason))
            throw std::runtime_error("generated artifact failed validation: " + validation_reason);

        if (!engine::cpu::write_drafter(spec.out, a))
            throw std::runtime_error("failed to write drafter artifact: " + spec.out);

        // Re-load to prove the written artifact survives the SHA-pin gate.
        auto loaded = engine::cpu::load_drafter(spec.out);
        if (loaded.width != spec.width || loaded.vocab != spec.vocab || loaded.max_draft != spec.max_draft)
            throw std::runtime_error("load-back mismatch after write");

        std::cout << "drafter_converter: wrote " << spec.out << "\n"
                  << "  width=" << spec.width << " vocab=" << spec.vocab
                  << " max_draft=" << spec.max_draft << " seed=" << spec.seed << "\n"
                  << "  machine_fingerprint=" << a.machine_fingerprint << "\n"
                  << "  payload_sha256=" << loaded.payload_sha256 << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "drafter_converter: " << e.what() << '\n';
        return 1;
    }
}

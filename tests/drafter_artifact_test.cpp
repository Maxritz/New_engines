#include "engine/drafter_artifact.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <random>

using namespace engine::cpu;
#define check(x) do { if(!(x)) throw std::runtime_error("drafter artifact test failed at line " + std::to_string(__LINE__)); } while(0)

namespace {
std::string payload_file_bytes(const std::string& path) { return path; }
}

int main() {
    try {
        const std::string path = "drafter_artifact_test.tmp";
        const std::string cache_path = "drafter_tune_cache_test.tmp";
        auto cleanup = [&]() { std::remove(path.c_str()); std::remove(cache_path.c_str()); };

        // 1. Build a deterministic artifact (converter path, via write_drafter)
        const std::uint32_t w = 8, v = 64;
        DrafterArtifact a;
        a.width = w; a.vocab = v; a.layers = 1; a.max_draft = 4;
        a.machine_fingerprint = "test-machine";
        const std::size_t n_hidden = std::size_t(v) * w, n_recur = std::size_t(w) * w, n_logits = std::size_t(v) * w;
        std::mt19937 gen(12345);
        a.hidden_weights.resize(n_hidden);
        a.recurrent_weights.resize(n_recur);
        a.logits_weights.resize(n_logits);
        for (auto& x : a.hidden_weights)   x = float(int(gen() % 2001) - 1000) / 1024.f;
        for (auto& x : a.recurrent_weights) x = float(int(gen() % 2001) - 1000) / 1024.f;
        for (auto& x : a.logits_weights)    x = float(int(gen() % 2001) - 1000) / 1024.f;

        std::string reason;
        check(validate_drafter_payload(a, reason));
        check(write_drafter(path, a));

        // 2. Load + validate round-trip
        auto loaded = load_drafter(path);
        check(loaded.width == w && loaded.vocab == v && loaded.layers == 1 && loaded.max_draft == 4);
        check(loaded.hidden_weights == a.hidden_weights &&
              loaded.recurrent_weights == a.recurrent_weights &&
              loaded.logits_weights == a.logits_weights);
        check(!loaded.payload_sha256.empty() && loaded.payload_sha256.size() == 64);
        std::cout << "  artifact round-trip PASS (sha=" << loaded.payload_sha256.substr(0, 16) << "...)\n";

        // 2b. Known-answer: the pinned payload hash for this deterministic
        // artifact must equal the FIPS 180-4 SHA-256 computed by an
        // independent implementation (captured 2026-12-17 via hashlib).
        check(loaded.payload_sha256 == "125d015ee30efd6a67dba0c14ba6711c39a277e12b4a00de3c375c4db5f1e279");
        std::cout << "  known-answer SHA-256 PASS (125d015e...)\n";

        // 3. SHA mismatch in payload -> fail-closed
        {
            std::ifstream in(path, std::ios::binary | std::ios::in);
            std::vector<unsigned char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            check(!raw.empty());
            // Flip a byte well inside the payload (past the header) to invalidate the SHA.
            raw[256 + 3] = raw[256 + 3] ^ 0xff;
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size()));
            out.flush();
            bool threw = false;
            std::string notice;
            try { load_drafter(path, &notice); } catch (const std::runtime_error&) { threw = true; }
            check(threw);
            check(!notice.empty() && notice.find("SHA-256 mismatch") != std::string::npos);
            std::cout << "  SHA mismatch fail-closed PASS (notice: " << notice.substr(0, 60) << "...)\n";
        }

        // 4. Write + load again (original bytes) — re-establish good state
        // (rewrite from `a` so later tests work)
        check(write_drafter(path, a));

        // 5. Corrupt magic -> fail-closed
        {
            std::ifstream in(path, std::ios::binary | std::ios::in);
            std::vector<unsigned char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            raw[0] = 'X';
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size()));
            bool threw = false;
            try { load_drafter(path); } catch (const std::runtime_error&) { threw = true; }
            check(threw);
            std::cout << "  bad magic fail-closed PASS\n";
        }

        // 6. Re-establish a valid artifact (bad magic was written in section 5)
        check(write_drafter(path, a));

        // 7. Missing file -> fail-closed
        {
            bool threw = false;
            try { load_drafter("definitely-missing-tmp.ned"); } catch (const std::runtime_error&) { threw = true; }
            check(threw);
            std::cout << "  missing file fail-closed PASS\n";
        }

        // 7. validate_drafter_payload: zero geometry + wrong sizes + non-finite
        {
            DrafterArtifact bad(a);
            bad.width = 0;
            check(!validate_drafter_payload(bad, reason));
            std::cout << "  validate: zero geometry rejected PASS\n";
            DrafterArtifact bad2 = a;
            bad2.hidden_weights.resize(1);
            check(!validate_drafter_payload(bad2, reason));
            std::cout << "  validate: wrong size rejected PASS\n";
            DrafterArtifact bad3 = a;
            bad3.logits_weights[0] = std::numeric_limits<float>::quiet_NaN();
            check(!validate_drafter_payload(bad3, reason));
            std::cout << "  validate: non-finite rejected PASS\n";
        }

        // 9. Tune-once cache: store + hit + stale
        auto loaded_sha = load_drafter(path).payload_sha256;
        std::string fingerprint = "test-machine";
        TuneOnceCache cache;
        cache.call_count = 3;
        cache.last_probed_logits = { 0.1f, 0.2f, 0.3f };
        check(tune_once_store(cache_path, loaded_sha, fingerprint, cache));
        TuneOnceCache got;
        check(tune_once_lookup(cache_path, loaded_sha, fingerprint, got));
        check(got.usable && got.call_count == 3 && got.last_probed_logits.size() == 3);
        std::cout << "  tune-once cache hit PASS\n";

        // stale: different SHA
        TuneOnceCache stale;
        check(!tune_once_lookup(cache_path, "0000000000000000000000000000000000000000000000000000000000000000", fingerprint, stale));
        // stale: different fingerprint
        check(!tune_once_lookup(cache_path, loaded_sha, "other-machine", stale));
        std::cout << "  tune-once cache stale rejected PASS\n";

        // 9. propose_logits: deterministic + feature-size mismatch
        DrafterArtifact good = load_drafter(path);
        std::vector<float> feature(w, 0.25f);
        auto logits1 = propose_logits(good, feature);
        auto logits2 = propose_logits(good, feature);
        check(logits1 == logits2);
        check(logits1.size() == v);
        for (float x : logits1) check(std::isfinite(x));
        bool threw = false;
        try { propose_logits(good, std::vector<float>(1, 0.5f)); } catch (const std::invalid_argument&) { threw = true; }
        check(threw);
        std::cout << "  propose_logits deterministic + feature-size mismatch PASS\n";

        cleanup();
        std::cout << "drafter artifact tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        std::remove("drafter_artifact_test.tmp");
        std::remove("drafter_tune_cache_test.tmp");
        return 1;
    }
}

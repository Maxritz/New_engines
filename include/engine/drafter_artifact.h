#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace engine::cpu {
// Independent drafter artifact format (docs/DRAFTER_ARTIFACT_SPEC.md).
//
// A companion drafter for the native MTP/EAGLE-3-style next-token path.
// Separate file, SHA-pinned payload, fail-closed loading. No prompt-lookup,
// EAGLE or Medusa dependencies are imported; this format exists independently.
//
// The artifact payload layout (little-endian fp32, width-float rows):
//   rows(vocab) hidden weights
//   rows(width) hidden->hidden weights
//   rows(vocab) logits weights
struct DrafterArtifact {
    std::uint32_t width = 0;
    std::uint32_t vocab = 0;
    std::uint32_t layers = 0;
    std::uint32_t max_draft = 0;
    std::string machine_fingerprint;  // recorded at conversion time
    std::string payload_sha256;       // lowercase hex of the payload
    // Parsed payload (fp32 rows); empty until load_drafter succeeds.
    std::vector<float> hidden_weights;   // vocab * width
    std::vector<float> recurrent_weights; // width * width
    std::vector<float> logits_weights;   // vocab * width
};

// Loads and verifies the artifact. Throws std::runtime_error on any
// failure (missing file, bad magic, unsupported version, SHA mismatch,
// size mismatch, negative or non-finite payload). Fail-closed.
DrafterArtifact load_drafter(const std::string& path, std::string* notice = nullptr);

// Writes an artifact. `payload_sha256` is computed from the payload here
// (not caller-provided), so a caller cannot pin a lying hash.
bool write_drafter(const std::string& path, const DrafterArtifact& artifact);

// Machine fingerprint for the tune-once cache. Empty string = unsupported.
std::string current_machine_fingerprint();

// Tune-once cache: stores the validated/tuned fingerprint for a (artifact
// hash, machine) pair. Reuse ONLY when both match; otherwise re-derive.
struct TuneOnceCache {
    bool usable = false;                     // cache hit with matching keys
    std::string artifact_sha256;             // the SHA-256 that was tuned
    std::string machine_fingerprint;         // the machine that was tuned
    std::vector<float> last_probed_logits;    // deterministic last-proposal logits (test fixture)
    std::uint64_t call_count = 0;
};

bool tune_once_lookup(const std::string& cache_path, const std::string& artifact_sha256,
                      const std::string& machine_fingerprint, TuneOnceCache& out);
bool tune_once_store(const std::string& cache_path, const std::string& artifact_sha256,
                     const std::string& machine_fingerprint, const TuneOnceCache& cache);

// Validation helpers (pure): hard structural checks on a parse result before
// any work is done.
bool validate_drafter_payload(const DrafterArtifact& artifact, std::string& reason);

// Cheap deterministic last-proposal logits from a feature vector, for the
// tune-once cache + tests. NOT used in a real decode path.
std::vector<float> propose_logits(const DrafterArtifact& artifact, const std::vector<float>& feature);

// Unified GGUF schema inspector for arch = "dflash" drafters.
// DFlash, DFlash2, and DSpark all share the same GGUF contract
// (general.architecture = "dflash", dflash.* metadata, blk.N.* tensors).
struct DFlashModelInfo {
    std::string architecture;
    std::string name;
    std::uint32_t block_count = 0;
    std::uint32_t embedding_length = 0;
    std::uint32_t feed_forward_length = 0;
    std::uint32_t head_count = 0;
    std::uint32_t head_count_kv = 0;
    std::uint32_t key_length = 0;
    std::uint32_t context_length = 0;
    float rms_epsilon = 0.0f;
    float rope_freq_base = 0.0f;
    std::uint64_t total_tensor_bytes = 0;
    std::size_t tensor_count = 0;
    std::vector<std::uint32_t> block_indices;
};

// Inspects and validates a DFlash / DFlash2 / DSpark GGUF file (fail-closed).
// Throws std::runtime_error on invalid architecture, missing/invalid dflash.*
// geometry, or mismatched blk.N.* block coverage.
DFlashModelInfo inspect_dflash_gguf(const std::string& path);

} // namespace engine::cpu

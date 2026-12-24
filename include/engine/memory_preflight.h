#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>

namespace engine::cpu {
// Thrown by the model-loading path (LlamaModel / FalconH1Model / Qwen35Model
// constructors) when the preflight rule refuses a load. The refusal message
// carries the full PreflightResult::message. Fail-closed, never silent.
struct PreflightRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Conservative memory preflight (docs/VELTRA_DESIGN_INPUTS.md §4).
//
// Before the engine loads a model, check_preflight compares the conservative
// requirement against the OS-reported free RAM. The requirement is
//   working_set + model_file + drafter + snapshot_cache_budget + margin
// and it must not over-claim headroom: on an unsupported platform or an
// unreadable source, the check REFUSES (fail-closed) rather than silently
// assuming enough memory.
//
// The explicit escape hatch is the env var NEW_ENGINE_PREFLIGHT_OVERRIDE=1
// (or options.override_enabled=true). When the override is used, the result
// carries reason "override-used" and the caller MUST print the notice printed
// by format_preflight_notice() before loading. A notice is always required:
// no silent bypass.
//
// Preflight answers the question "can this load proceed" — it does not resize
// or pad buffers; the engine stops with a clear message on failure.
struct PreflightOptions {
    std::uint64_t working_set_bytes = 0;     // engine-resident memory (KV, scratch)
    std::uint64_t model_file_bytes = 0;      // GGUF / model file bytes
    std::uint64_t drafter_bytes = 0;         // MTP/EAGLE drafter artifact, if any
    std::uint64_t snapshot_cache_bytes = 0;  // prefix-cache byte budget requested
    std::uint64_t margin_bytes = 64ull << 20;  // documented conservative default
    std::uint64_t min_free_bytes = 0;        // extra floor (0 = none)
    bool override_enabled = false;
};

struct PreflightResult {
    bool ok = false;
    std::string reason;      // "ok" | "insufficient-memory" | "unavailable-source" | "override-used"
    std::string message;     // human-readable, for the caller/operator
    std::uint64_t available = 0;
    std::uint64_t required = 0;
    std::uint64_t snapshot_cache_cap = 0;  // remaining bytes the snapshot cache may budget (0 = refused)
};

// Reads available RAM conservatively. Returns 0 when the source is
// unavailable or unreadable (caller must fail closed).
std::uint64_t read_available_memory_bytes() noexcept;

// The core check, split out for testing: available_bytes + available=false
// simulate an unreadable source. Pure.
PreflightResult check_preflight_impl(const PreflightOptions& options,
                                     std::uint64_t available_bytes,
                                     bool source_available) noexcept;

// Public check: reads the real OS source and applies the options.
PreflightResult check_preflight(const PreflightOptions& options) noexcept;

// Notice printed before loading when the override path is taken.
std::string format_preflight_notice(const PreflightResult& result);

// Env-var override detection (documented as the explicit escape hatch).
bool env_override_requested() noexcept;

// One-call load-time guard used by the engine's model-loading ctors.
// working_set_bytes is the caller-supplied engine-resident working-set
// upper bound (weights + KV + scratch; use the documented conservative
// estimate — a weight limit is an upper bound, not an actual). model file
// bytes are stat'ed at the call site.
// Throws PreflightRefused when the rule refuses (never silently). The
// explicit override (env var or override_enabled) prints the required
// notice to stderr before returning; otherwise the caller never proceeds.
void preflight_load(const std::string& model_path,
                    std::uint64_t working_set_bytes,
                    std::uint64_t drafter_bytes = 0,
                    std::uint64_t snapshot_cache_bytes = 0,
                    bool override_enabled = false);

} // namespace engine::cpu

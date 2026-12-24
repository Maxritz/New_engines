#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace engine::cpu {
// Hardware-aware auto-tuning (docs/VELTRA_DESIGN_INPUTS.md §1).
//
// Linux: probes /sys/devices/system/cpu + /proc/cpuinfo for physical vs SMT
// core counts and SMT siblings. Unsupported platforms (e.g. Windows) return
// topology_supported=false — the tuner fails closed and does NOT fabricate
// thread counts.
//
// The sweep measures aggregate memory bandwidth via a streaming-copy loop
// across thread counts in a bounded, early-terminating window, then selects
// the smallest count at >= 95% of the best measured bandwidth (documented in
// docs/VELTRA_DESIGN_INPUTS.md §1). The sweep is caller-visible, loggable,
// and never silently applied: final threads are CLI > env > config > probe,
// with each value tagged by its source.

struct HardwareInfo {
    bool topology_supported = false;  // false on unsupported platforms (fail-closed)
    std::string os = "unknown";
    std::string cpu_model = "unknown";
    std::size_t logical_cores = 0;
    std::size_t physical_cores = 0;   // unique physical cores (SMT siblings skipped)
    std::size_t s_mt = 0;             // SMT threads per physical core (1 or 2)
    std::size_t max_meaningful = 0;   // largest thread count the sweep may pick
    std::string machine_fingerprint;  // stable, machine-specific string
};

HardwareInfo probe_hardware();

struct SweepPoint { std::size_t threads; double bytes_per_second; };

// Measure aggregate bytes/sec across `thread_counts` via a streaming-copy
// loop on a fixed buffer. Returns empty (never partial) when the platform is
// unsupported. Buffer capped at 64 MiB per measurement to stay conservative.
std::vector<SweepPoint> sweep_bandwidth(std::vector<std::size_t> thread_counts);

// Returns the smallest count at >= 95%-of-best; 0 on empty sweeps.
std::size_t select_thread_count(const std::vector<SweepPoint>& sweeps);

struct TuningProfile {
    std::string machine_fingerprint;
    std::size_t prefill_threads = 0;
    std::size_t decode_threads = 0;
    std::vector<SweepPoint> sweeps;
    std::string source = "probe";
};

// Load a stored profile and REJECT it (returning false, with the notice set)
// when its fingerprint does not match the current machine — a copied or
// stale profile is never applied.
bool load_profile(const std::string& path, const std::string& current_fingerprint,
                  TuningProfile& out, std::string* notice);

// Save a profile. Returns false on I/O failure (never silent).
bool save_profile(const std::string& path, const TuningProfile& profile);

struct Resolution {
    std::size_t prefill_threads = 0;
    std::size_t decode_threads = 0;
    std::string prefill_source = "default";  // "cli" | "env" | "config" | "probe" | "default"
    std::string decode_source = "default";
};

// CLI > env > config > probe/default precedence. Any missing layer simply
// falls through to the next; it is never a hard failure on Linux.
Resolution resolve_threads(std::optional<std::size_t> cli_prefill,
                           std::optional<std::size_t> cli_decode,
                           std::optional<std::size_t> env_prefill,
                           std::optional<std::size_t> env_decode,
                           const TuningProfile* config,
                           const HardwareInfo& hw,
                           const std::vector<SweepPoint>& probe_sweeps);

// ---------------- Startup wiring (docs/VELTRA_DESIGN_INPUTS.md §1) ----------------
// Final effective configuration, printed at startup before the model is
// loaded. Precedence is CLI > env > config (profile) > probe/default; each
// resolved value is tagged by its source in the report. A stored profile
// whose fingerprint does not match the current machine is REJECTED with a
// notice and never applied.
//
// Env vars (documented):
//   NEW_ENGINE_PREFILL_THREADS / NEW_ENGINE_DECODE_THREADS — integer 1..64
//   NEW_ENGINE_TUNING_PROFILE — path to a stored profile (loaded + fingerprint-guarded)
//   NEW_ENGINE_SWEEP=1 — run the measured bandwidth sweep (opt-in, expensive)
//
// The sweep is NOT run by default; the probe-only path resolves from CLI/env/
// config/probe-fallback without measuring.
struct AutoTuneRequest {
    std::optional<std::size_t> cli_prefill;   // CLI override (highest precedence)
    std::optional<std::size_t> cli_decode;
    const char* config_path = nullptr;        // profile path (from CLI/env)
    bool sweep = false;                       // run the measured sweep (opt-in)
    bool load_env = true;                     // read NEW_ENGINE_* env vars
};
struct AutoTuneResult {
    Resolution resolution;        // final effective threads + sources
    HardwareInfo hardware;        // probed topology + fingerprint
    std::vector<SweepPoint> sweeps; // measured (empty when sweep is off)
    bool profile_loaded = false;  // a valid (fingerprint-matching) profile was applied
    std::string notice;           // non-empty only when a profile was rejected / unreadable
    std::string report;           // multi-line, printed at startup
};
// Parses the given NEW_ENGINE_* env var ("1".."64"); invalid/empty => nullopt.
std::optional<std::size_t> env_threads(const char* name) noexcept;
AutoTuneResult auto_tune_threads(const AutoTuneRequest& request);

} // namespace engine::cpu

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

} // namespace engine::cpu

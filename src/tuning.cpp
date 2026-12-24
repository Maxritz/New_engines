#include "engine/tuning.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <iomanip>
#include <sstream>
#include <string>

namespace engine::cpu {

// ---------------- Topology probe ----------------
HardwareInfo probe_hardware() {
    HardwareInfo hw;
#ifdef __linux__
    hw.os = "linux";
    hw.topology_supported = true;
    // /proc/cpuinfo: model name + processor count
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    std::size_t logical = 0;
    while (std::getline(in, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) hw.cpu_model = line.substr(pos + 1);
        } else if (line.rfind("processor", 0) == 0) {
            ++logical;
        }
    }
    hw.logical_cores = logical ? logical : 1;
    // /sys/devices/system/cpu: physical cores and SMT siblings.
    // Physical cores = unique (package, core) pairs. SMT siblings (separate
    // log.cores with the same package+core) are counted as logical cores only.
    std::set<std::string> core_set;
    for (std::size_t cpu = 0; cpu < hw.logical_cores; ++cpu) {
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        std::string pkg, core;
        auto read = [&](const char* f, std::string& v) {
            std::ifstream in(base + f);
            if (!in) return;
            std::string line;
            while (std::getline(in, line)) {
                while (!line.empty() && (line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
                if (!line.empty()) { v = line; break; }
            }
        };
        read("physical_package_id", pkg);
        read("core_id", core);
        if (!pkg.empty() && !core.empty()) core_set.insert(pkg + ":" + core);
    }
    hw.physical_cores = core_set.empty() ? hw.logical_cores : core_set.size();
    hw.s_mt = hw.logical_cores / hw.physical_cores > 1 ? hw.logical_cores / hw.physical_cores : 1;
    if (hw.physical_cores == 0) { hw.physical_cores = hw.logical_cores; hw.s_mt = 1; }
    // Max meaningful count: never above the logical cores, but don't offer
    // more than twice the physical cores (SMT). Sweep sizes also *other* SMT
    // siblings; we still allow up to 8 so the sweep can show diminishing returns.
    hw.max_meaningful = std::min(hw.logical_cores, hw.physical_cores * 2);
    if (hw.max_meaningful == 0) hw.max_meaningful = hw.logical_cores;
    if (hw.max_meaningful > 8) hw.max_meaningful = 8;
    // Fingerprint: stable, machine-specific, designed so a copied profile from
    // another machine won't match.
    std::ostringstream fp;
    fp << "linux" << ":" << hw.cpu_model << ":" << hw.logical_cores << ":"
       << hw.physical_cores << ":" << hw.s_mt << ":" << hw.max_meaningful;
    hw.machine_fingerprint = fp.str();
#else
    hw.os = "unknown";
    hw.topology_supported = false;  // fail closed
    hw.logical_cores = 0;
    hw.physical_cores = 0;
    hw.s_mt = 0;
    hw.max_meaningful = 0;
    hw.machine_fingerprint = "unsupported";
#endif
    return hw;
}

// ---------------- Bandwidth sweep ----------------
std::vector<SweepPoint> sweep_bandwidth(std::vector<std::size_t> thread_counts) {
    std::vector<SweepPoint> out;
#ifndef __linux__
    (void)thread_counts;
    return out;  // unsupported: caller must fail closed
#else
    constexpr std::uint64_t buffer_bytes = 64ull << 20;  // conservative 64 MiB
    constexpr std::size_t chunks_per_thread = 4;
    struct Result { std::size_t threads; double bw; };
    std::vector<Result> results;
    for (std::size_t t : thread_counts) {
        if (t == 0 || t > 64) continue;
        try {
            std::vector<std::uint8_t> src(buffer_bytes, 0x5a), dst(buffer_bytes, 0);
            std::size_t chunk = buffer_bytes / (t * chunks_per_thread);
            if (chunk < 65536) chunk = 65536;  // avoid tiny chunks
            std::size_t chunks = buffer_bytes / chunk;
            ThreadPool pool(t);
            auto start = std::chrono::steady_clock::now();
            pool.run(chunks, [&](std::size_t beg, std::size_t end) {
                for (std::size_t i = beg; i < end; ++i)
                    std::memcpy(dst.data() + i * chunk, src.data() + i * chunk, chunk);
            });
            auto end = std::chrono::steady_clock::now();
            double seconds = std::chrono::duration<double>(end - start).count();
            if (seconds <= 0.0) continue;
            double bw = double(chunks * chunk) / seconds;
            results.push_back({t, bw});
        } catch (const std::exception&) {
            // Skip this count; never fabricate a value.
        }
    }
    for (const auto& r : results) out.push_back({r.threads, r.bw});
    std::sort(out.begin(), out.end(), [](const SweepPoint& a, const SweepPoint& b) { return a.threads < b.threads; });
    return out;
#endif
}

// ---------------- 95%-of-best selection ----------------
std::size_t select_thread_count(const std::vector<SweepPoint>& sweeps) {
    if (sweeps.empty()) return 0;
    double best = 0.0;
    for (const auto& s : sweeps) best = std::max(best, s.bytes_per_second);
    for (const auto& s : sweeps) {
        if (s.bytes_per_second >= 0.95 * best) return s.threads;
    }
    // Fallback: last point that exists (we should have taken the first match).
    return sweeps.back().threads;
}

// ---------------- Profile save/load with fingerprint guard ----------------
bool save_profile(const std::string& path, const TuningProfile& profile) {
    std::ofstream out(path);
    if (!out) return false;
    out << "machine_fingerprint=" << profile.machine_fingerprint << "\n"
        << "prefill_threads=" << profile.prefill_threads << "\n"
        << "decode_threads=" << profile.decode_threads << "\n"
        << "source=" << profile.source << "\n"
        << "sweeps=";
    bool first = true;
    for (const auto& s : profile.sweeps) {
        if (!first) out << ",";
        first = false;
        out << s.threads << ":" << s.bytes_per_second;
    }
    out << "\n";
    if (!out) return false;
    out.flush();
    return bool(out);
}

bool load_profile(const std::string& path, const std::string& current_fingerprint,
                  TuningProfile& out, std::string* notice) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    std::string fp, src;
    std::size_t prefill = 0, decode = 0;
    std::vector<SweepPoint> sweeps;
    while (std::getline(in, line)) {
        if (line.rfind("machine_fingerprint=", 0) == 0) fp = line.substr(std::string("machine_fingerprint=").size());
        else if (line.rfind("prefill_threads=", 0) == 0) prefill = std::strtoull(line.substr(std::string("prefill_threads=").size()).c_str(), nullptr, 10);
        else if (line.rfind("decode_threads=", 0) == 0) decode = std::strtoull(line.substr(std::string("decode_threads=").size()).c_str(), nullptr, 10);
        else if (line.rfind("source=", 0) == 0) src = line.substr(std::string("source=").size());
        else if (line.rfind("sweeps=", 0) == 0) {
            auto rest = line.substr(std::string("sweeps=").size());
            std::stringstream ss(rest);
            std::string token;
            while (std::getline(ss, token, ',')) {
                auto colon = token.find(':');
                if (colon == std::string::npos) continue;
                auto t = std::strtoull(token.substr(0, colon).c_str(), nullptr, 10);
                auto bw = std::stod(token.substr(colon + 1));
                sweeps.push_back({std::size_t(t), bw});
            }
        }
    }
    if (fp.empty() || src.empty()) return false;
    if (fp != current_fingerprint) {
        if (notice) *notice = "tuning profile for a DIFFERENT machine rejected (fingerprint mismatch): stored=" + fp + " current=" + current_fingerprint;
        return false;
    }
    out.machine_fingerprint = fp;
    out.prefill_threads = prefill;
    out.decode_threads = decode;
    out.sweeps = sweeps;
    out.source = src;
    return true;
}

// ---------------- Precedence ----------------
Resolution resolve_threads(std::optional<std::size_t> cli_prefill,
                           std::optional<std::size_t> cli_decode,
                           std::optional<std::size_t> env_prefill,
                           std::optional<std::size_t> env_decode,
                           const TuningProfile* config,
                           const HardwareInfo& hw,
                           const std::vector<SweepPoint>& probe_sweeps) {
    Resolution r;
    // prefill
    if (cli_prefill.has_value()) { r.prefill_threads = *cli_prefill; r.prefill_source = "cli"; }
    else if (env_prefill.has_value()) { r.prefill_threads = *env_prefill; r.prefill_source = "env"; }
    else if (config && config->prefill_threads > 0) { r.prefill_threads = config->prefill_threads; r.prefill_source = "config"; }
    else if (!probe_sweeps.empty()) { r.prefill_threads = select_thread_count(probe_sweeps); r.prefill_source = "probe"; }
    else if (hw.max_meaningful > 0) { r.prefill_threads = hw.max_meaningful; r.prefill_source = "default"; }
    // decode
    if (cli_decode.has_value()) { r.decode_threads = *cli_decode; r.decode_source = "cli"; }
    else if (env_decode.has_value()) { r.decode_threads = *env_decode; r.decode_source = "env"; }
    else if (config && config->decode_threads > 0) { r.decode_threads = config->decode_threads; r.decode_source = "config"; }
    else if (!probe_sweeps.empty()) { r.decode_threads = select_thread_count(probe_sweeps); r.decode_source = "probe"; }
    else if (hw.max_meaningful > 0) { r.decode_threads = std::max<std::size_t>(1, hw.max_meaningful / 2); r.decode_source = "default"; }
    return r;
}

// ---------------- Startup wiring ----------------
std::optional<std::size_t> env_threads(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return std::nullopt;
    try {
        auto raw = std::strtoull(v, nullptr, 10);
        if (raw < 1 || raw > 64) return std::nullopt;
        return std::size_t(raw);
    } catch (const std::exception&) { return std::nullopt; }
}

AutoTuneResult auto_tune_threads(const AutoTuneRequest& request) {
    AutoTuneResult r;
    r.hardware = probe_hardware();
    const HardwareInfo& hw = r.hardware;

    std::optional<std::size_t> env_prefill, env_decode;
    if (request.load_env) {
        env_prefill = env_threads("NEW_ENGINE_PREFILL_THREADS");
        env_decode = env_threads("NEW_ENGINE_DECODE_THREADS");
    }

    // Config profile (fingerprint-guarded; never apply a stale/copied one).
    std::optional<TuningProfile> profile;
    std::string profile_notice;
    if (request.config_path && *request.config_path) {
        TuningProfile stored; std::string notice;
        if (load_profile(request.config_path, hw.machine_fingerprint, stored, &notice)) {
            profile = stored; r.profile_loaded = true;
        } else {
            profile_notice = notice.empty()
                ? std::string("tuning profile not found or unreadable: ") + request.config_path
                : notice;
        }
    }

    // Optional measured sweep (caller-visible; never silently applied).
    if (request.sweep && hw.topology_supported && hw.max_meaningful > 0) {
        std::vector<std::size_t> counts{1};
        for (std::size_t i = 2; i <= hw.max_meaningful && i <= 8; ++i) counts.push_back(i);
        r.sweeps = sweep_bandwidth(counts);
    }

    r.resolution = resolve_threads(request.cli_prefill, request.cli_decode, env_prefill,
                                   env_decode, profile ? &*profile : nullptr, hw, r.sweeps);

    std::ostringstream rep;
    rep << "hardware=" << hw.os << " cpu=" << hw.cpu_model << " logical=" << hw.logical_cores
        << " physical=" << hw.physical_cores << " s_mt=" << hw.s_mt
        << " max_meaningful=" << hw.max_meaningful;
    rep << " fingerprint=" << hw.machine_fingerprint;
    rep << "\nprefill_threads=" << r.resolution.prefill_threads << " (" << r.resolution.prefill_source << ")"
        << " decode_threads=" << r.resolution.decode_threads << " (" << r.resolution.decode_source << ")";
    rep << " pin_order=not-supported-in-this-engine"
        << " snapshot_cache_budget=not-budgeted-here";
    if (!r.sweeps.empty()) {
        rep << "\nsweep=";
        for (const auto& s : r.sweeps) rep << s.threads << ":"
            << std::fixed << std::setprecision(2) << s.bytes_per_second << "B/s ";
    }
    if (r.profile_loaded) rep << "\nprofile=loaded";
    if (!profile_notice.empty()) rep << "\nprofile_notice=" << profile_notice;
    r.notice = profile_notice;
    r.report = rep.str();
    return r;
}

} // namespace engine::cpu

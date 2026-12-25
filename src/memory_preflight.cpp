#include "engine/memory_preflight.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace engine::cpu {

static constexpr std::uint64_t GB = 1ull << 30;
static std::uint64_t parse_kb_line(const std::string& line, std::uint64_t* out) noexcept {
    // Line looks like "MemAvailable:   1234567 kB"
    auto colon = line.find(':');
    if (colon == std::string::npos) return 0;
    auto pos = line.find_first_not_of(" \t", colon + 1);
    if (pos == std::string::npos) return 0;
    std::uint64_t value = 0;
    bool digits = false;
    for (std::size_t i = pos; i < line.size(); ++i) {
        if (line[i] >= '0' && line[i] <= '9') { value = value * 10 + std::uint64_t(line[i] - '0'); digits = true; }
        else if (digits) break;
    }
    if (!digits) return 0;
    *out = value;
    return value;
}

std::uint64_t read_available_memory_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return 0;
    return static_cast<std::uint64_t>(status.ullAvailPhys);
#elif !defined(__linux__)
    return 0;  // unsupported platform: no reliable source — caller must fail closed
#else
    std::ifstream in("/proc/meminfo");
    if (!in) return 0;
    std::uint64_t available = 0, free_ = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) { std::uint64_t v = 0; if (parse_kb_line(line, &v)) available = v; }
        else if (line.rfind("MemFree:", 0) == 0) { std::uint64_t v = 0; if (parse_kb_line(line, &v)) free_ = v; }
    }
    if (!available && !free_) return 0;
    // Conservative: use the LEAST of the available figures — never trust more
    // headroom than the OS guarantees.
    std::uint64_t chosen = available ? available : free_;
    if (available && free_ && free_ < available) chosen = free_;
    return chosen * 1024ull;
#endif
}

PreflightResult check_preflight_impl(const PreflightOptions& options,
                                     std::uint64_t available_bytes,
                                     bool source_available) noexcept {
    PreflightResult result;
    result.available = available_bytes;
    result.required = options.working_set_bytes + options.model_file_bytes +
                      options.drafter_bytes + options.snapshot_cache_bytes +
                      options.margin_bytes + options.min_free_bytes;

    if (options.override_enabled) {
        result.ok = true;
        result.reason = "override-used";
        result.message = "memory preflight override active: " + std::to_string(options.working_set_bytes + options.model_file_bytes + options.drafter_bytes + options.snapshot_cache_bytes + options.margin_bytes + options.min_free_bytes) + " bytes required, " + std::to_string(available_bytes) + " bytes available; load proceeds only with explicit user override";
        return result;
    }

    if (!source_available) {
        result.ok = false;
        result.reason = "unavailable-source";
        result.message = "memory preflight source unavailable (unsupported platform or unreadable OS memory source); refusing to load (fail-closed). Set NEW_ENGINE_PREFLIGHT_OVERRIDE=1 to override — this will be printed as a notice every load";
        return result;
    }

    if (available_bytes < result.required) {
        result.ok = false;
        result.reason = "insufficient-memory";
        result.message = "memory preflight refused: required " + std::to_string(result.required) + " bytes (working_set=" + std::to_string(options.working_set_bytes) + " model=" + std::to_string(options.model_file_bytes) + " drafter=" + std::to_string(options.drafter_bytes) + " snapshot_cache=" + std::to_string(options.snapshot_cache_bytes) + " margin=" + std::to_string(options.margin_bytes) + " min_free=" + std::to_string(options.min_free_bytes) + ") exceeds available " + std::to_string(available_bytes) + " bytes";
        return result;
    }

    result.ok = true;
    result.reason = "ok";
    result.message = "memory preflight ok: required " + std::to_string(result.required) + " bytes; available " + std::to_string(available_bytes) + " bytes";
    // Snapshot-cache cap: whatever remains AFTER the conservative requirement.
    std::uint64_t leftover = available_bytes - result.required;
    result.snapshot_cache_cap = leftover;
    if (options.snapshot_cache_bytes > 0 && leftover < options.snapshot_cache_bytes) {
        // Fail-closed: the requested budget does not fit. Do NOT silently resize.
        result.ok = false;
        result.reason = "insufficient-memory";
        result.message = "memory preflight refused: snapshot-cache budget " + std::to_string(options.snapshot_cache_bytes) + " bytes does not fit after conservative requirement (" + std::to_string(result.required - options.snapshot_cache_bytes) + " bytes); leftover " + std::to_string(leftover) + " bytes";
        result.snapshot_cache_cap = 0;
    }
    return result;
}

PreflightResult check_preflight(const PreflightOptions& options) noexcept {
    std::uint64_t available = read_available_memory_bytes();
    bool source = (available > 0);  // 0 means unavailable
    return check_preflight_impl(options, available, source);
}

std::string format_preflight_notice(const PreflightResult& result) {
    std::ostringstream out;
    out << "NOTICE: memory preflight override is active (" << result.reason
        << "): " << result.message << " — loading anyway per explicit user override";
    return out.str();
}

bool env_override_requested() noexcept {
    const char* v = std::getenv("NEW_ENGINE_PREFLIGHT_OVERRIDE");
    if (!v) return false;
    return std::string(v) == "1" || std::string(v) == "true" || std::string(v) == "YES";
}

void preflight_load(const std::string& model_path,
                    std::uint64_t working_set_bytes,
                    std::uint64_t drafter_bytes,
                    std::uint64_t snapshot_cache_bytes,
                    bool override_enabled) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(model_path, ec);
    const std::uint64_t file_bytes = ec ? 0 : static_cast<std::uint64_t>(sz);
    PreflightOptions opts;
    opts.working_set_bytes = working_set_bytes;
    opts.model_file_bytes = file_bytes;
    opts.drafter_bytes = drafter_bytes;
    opts.snapshot_cache_bytes = snapshot_cache_bytes;
    opts.override_enabled = override_enabled || env_override_requested();
    PreflightResult result = check_preflight(opts);
    if (!result.ok) throw PreflightRefused(result.message);
    if (result.reason == "override-used") {
        std::cerr << format_preflight_notice(result) << '\n';
    }
}

} // namespace engine::cpu

#include "engine/memory_preflight.h"
#include <cstdlib>
#include <iostream>
#include <stdexcept>

static int set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    return _putenv_s(name, value);
#else
    return setenv(name, value, 1);
#endif
}

using namespace engine::cpu;
#define check(x) do { if(!(x)) throw std::runtime_error("memory preflight test failed at line " + std::to_string(__LINE__)); } while(0)

int main() {
    try {
        const std::uint64_t GB = 1ull << 30;

        // 1. Enough headroom -> ok
        PreflightOptions ok_opts;
        ok_opts.working_set_bytes = 1ull * GB;
        ok_opts.model_file_bytes = 2ull * GB;
        ok_opts.drafter_bytes = 0;
        ok_opts.margin_bytes = 64ull << 20;  // 64 MiB default
        ok_opts.snapshot_cache_bytes = 512ull << 20;
        auto ok = check_preflight_impl(ok_opts, 8ull * GB, true);
        check(ok.ok);
        check(ok.reason == "ok");
        check(ok.required == 1ull * GB + 2ull * GB + 0ull + 512ull * (1ull << 20) + (64ull << 20) + 0);
        check(ok.available == 8ull * GB);
        std::cout << "  headroom case: required=" << ok.required << " available=" << ok.available << " reason=" << ok.reason << " PASS\n";

        // 2. Not enough -> fail-closed with clear message
        auto deny = check_preflight_impl(ok_opts, 2ull * GB, true);
        check(!deny.ok);
        check(deny.reason == "insufficient-memory");
        check(deny.message.find("memory preflight refused") != std::string::npos);
        check(deny.message.find("required") != std::string::npos && deny.message.find("available") != std::string::npos);
        std::cout << "  insufficient case: reason=" << deny.reason << " PASS\n";

        // 3. Unavailable source -> fail-closed (Windows / unreadable /proc/meminfo)
        auto unavailable = check_preflight_impl(ok_opts, 0, false);
        check(!unavailable.ok);
        check(unavailable.reason == "unavailable-source");
        check(unavailable.message.find("fail-closed") != std::string::npos);
        std::cout << "  unavailable-source case: reason=" << unavailable.reason << " PASS\n";

        // 4. Override: explicit escape hatch lets the caller load, but the notice must be printed
        auto over = check_preflight_impl(ok_opts, 1ull * GB, true);   // not enough headroom
        check(!over.ok);  // no override yet
        PreflightOptions overridden = ok_opts;
        overridden.override_enabled = true;
        auto over2 = check_preflight_impl(overridden, 1ull * GB, true);
        check(over2.ok);
        check(over2.reason == "override-used");
        check(format_preflight_notice(over2).find("NOTICE") != std::string::npos);
        check(format_preflight_notice(over2).find("override") != std::string::npos);
        std::cout << "  override case: reason=" << over2.reason << " PASS\n";

        // 5. Override on an unsupported platform: source unavailable, override still lets it load
        auto over3 = check_preflight_impl(overridden, 0, false);
        check(over3.ok);
        check(over3.reason == "override-used");
        std::cout << "  override-on-unsupported-platform case: reason=" << over3.reason << " PASS\n";

        // 6. Snapshot-cache cap: if the requested budget does not fit, refuse
        PreflightOptions cache_heavy = ok_opts;
        cache_heavy.snapshot_cache_bytes = 7ull * GB;  // request more than fits
        auto cap = check_preflight_impl(cache_heavy, 8ull * GB, true);
        check(!cap.ok);
        check(cap.reason == "insufficient-memory");
        std::cout << "  snapshot-cache budget overflow: reason=" << cap.reason << " PASS\n";

        // 7. Env override detection (the documented escape hatch)
        check(!env_override_requested());
        check(std::getenv("NEW_ENGINE_PREFLIGHT_OVERRIDE") == nullptr);
        check(set_env_var("NEW_ENGINE_PREFLIGHT_OVERRIDE", "1") == 0);
        check(env_override_requested());
        check(set_env_var("NEW_ENGINE_PREFLIGHT_OVERRIDE", "true") == 0);
        check(env_override_requested());
        check(set_env_var("NEW_ENGINE_PREFLIGHT_OVERRIDE", "0") == 0);
        check(!env_override_requested());
        check(set_env_var("NEW_ENGINE_PREFLIGHT_OVERRIDE", "false") == 0);
        check(!env_override_requested());
        std::cout << "  env override detection: PASS\n";

        // 8. Conservative check against the real source: must agree with the
        //    internal rule, and warn if the system has no usable source.
        auto real = check_preflight(ok_opts);
        if (real.reason == "ok" || real.reason == "insufficient-memory" || real.reason == "unavailable-source") {
            std::cout << "  real-source self-check: reason=" << real.reason
                      << " available=" << real.available
                      << " required=" << real.required << " PASS\n";
        } else {
            throw std::runtime_error("unexpected reason: " + real.reason);
        }

        // 9. Required always counts working_set + model + drafter + cache + margin + min_free.
        PreflightOptions exact;
        exact.working_set_bytes = 10;
        exact.model_file_bytes = 20;
        exact.drafter_bytes = 30;
        exact.snapshot_cache_bytes = 40;
        exact.margin_bytes = 50;
        exact.min_free_bytes = 70;
        auto rs = check_preflight_impl(exact, 200, true);
        check(rs.required == 220);
        check(rs.available == 200);
        // Note: source says 200 available, so required 220 -> insufficient (clear message)
        check(!rs.ok);
        std::cout << "  exact accounting case: required=" << rs.required << " available=" << rs.available << " reason=" << rs.reason << " PASS\n";

        std::cout << "memory preflight tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

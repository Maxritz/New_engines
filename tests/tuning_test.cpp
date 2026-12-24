#include "engine/tuning.h"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace engine::cpu;
#define check(x) do { if(!(x)) throw std::runtime_error("tuning test failed at line " + std::to_string(__LINE__)); } while(0)

int main() {
    try {
        // 1. Topology probe
        auto hw = probe_hardware();
        std::cout << "  topology: os=" << hw.os << " logical=" << hw.logical_cores
                  << " physical=" << hw.physical_cores << " s_mt=" << hw.s_mt
                  << " max_meaningful=" << hw.max_meaningful
                  << " supported=" << hw.topology_supported << "\n";
#ifdef __linux__
        check(hw.topology_supported);
        check(hw.logical_cores >= 1);
        check(hw.physical_cores >= 1 && hw.physical_cores <= hw.logical_cores);
        check(hw.s_mt >= 1);
        check(hw.max_meaningful >= 1 && hw.max_meaningful <= hw.logical_cores);
        check(!hw.machine_fingerprint.empty());
        std::cout << "  topology checks PASS\n";
#else
        check(!hw.topology_supported);
        std::cout << "  topology checks PASS (unsupported-platform fail-closed)\n";
#endif

        // 2. Selection rule (pure)
        {
            std::vector<SweepPoint> sweeps = {
                {1, 1.00e9}, {2, 1.85e9}, {4, 2.00e9}, {8, 2.05e9},  // 8 = best
            };
            auto pick = select_thread_count(sweeps);
            // 95% of best (2.05e9) = 1.9475e9; the smallest count meeting that is 4 (2.00e9 >= 1.9475e9).
            check(pick == 4);
            std::cout << "  selection rule: pick=" << pick << " PASS\n";
        }
        {
            std::vector<SweepPoint> sweeps = {
                {1, 1.00e9}, {2, 1.05e9}, {4, 1.00e9},
            };
            // best = 1.05e9; 95% = 0.9975e9; smallest count >= that is 1 (1.00e9 >= 0.9975e9).
            check(select_thread_count(sweeps) == 1);
            std::cout << "  selection rule (flat sweep) PASS\n";
        }
        {
            std::vector<SweepPoint> sweeps = {};
            check(select_thread_count(sweeps) == 0);
            std::cout << "  selection rule (empty) PASS\n";
        }

        // 3. Sweep (Linux only; simple early-exit path otherwise)
        if (hw.topology_supported) {
            auto sweeps = sweep_bandwidth({1, 2});
            check(!sweeps.empty());
            for (const auto& s : sweeps) check(s.bytes_per_second > 0.0);
            std::cout << "  sweep (threads 1,2): ";
            for (const auto& s : sweeps) std::cout << s.threads << ":" << (int)(s.bytes_per_second / (1e9)) << "GB/s ";
            std::cout << " PASS\n";
        } else {
            std::cout << "  sweep: unsupported platform, skipped (fail-closed) PASS\n";
        }

        // 4. Save/load profile with fingerprint guard
        TuningProfile p;
        p.machine_fingerprint = hw.machine_fingerprint;
        p.prefill_threads = 2;
        p.decode_threads = 2;
        p.source = "probe";
        p.sweeps = {{1, 1.0e9}, {2, 1.9e9}};
        const std::string path = "tuning_profile_test.tmp";
        struct Cleanup { ~Cleanup() { std::remove(path.c_str()); } std::string path; } cleanup{path};
        check(save_profile(path, p));
        TuningProfile loaded;
        std::string notice;
        check(load_profile(path, hw.machine_fingerprint, loaded, &notice));
        check(loaded.prefill_threads == 2 && loaded.decode_threads == 2);
        check(loaded.source == "probe");
        check(loaded.sweeps.size() == 2);
        std::cout << "  profile save/load (match) PASS\n";

        // 5. Fingerprint mismatch -> rejected with notice
        TuningProfile stale;
        std::string stale_notice = "";
        bool rejected = load_profile(path, "unrelated-machine-fingerprint", stale, &stale_notice);
        check(!rejected);
        check(stale_notice.find("DIFFERENT machine") != std::string::npos);
        std::cout << "  profile rejection (fingerprint mismatch): notice=\"" << stale_notice << "\" PASS\n";

        // 6. Absent file -> false
        check(!load_profile("definitely-missing-file.tmp", hw.machine_fingerprint, stale, nullptr));
        std::cout << "  missing file rejection PASS\n";

        // 7. Precedence: CLI > env > config > probe > default
        {
            Resolution r = resolve_threads(
                /*cli_prefill=*/2, /*cli_decode=*/3,
                /*env_prefill=*/std::optional<std::size_t>(4),
                /*env_decode=*/std::optional<std::size_t>(5),
                /*config=*/nullptr, hw, /*probe_sweeps=*/{{1,1.0e9},{2,1.9e9}});
            check(r.prefill_threads == 2 && r.prefill_source == "cli");
            check(r.decode_threads == 3 && r.decode_source == "cli");
            std::cout << "  precedence: cli wins over env/config/probe PASS\n";
        }
        {
            TuningProfile cfg;
            cfg.prefill_threads = 7; cfg.decode_threads = 11;
            Resolution r = resolve_threads(
                std::nullopt, std::nullopt,
                /*env_prefill=*/std::optional<std::size_t>(4),
                /*env_decode=*/std::optional<std::size_t>(5),
                &cfg, hw, /*probe_sweeps=*/{{1,1.0e9},{2,1.9e9}});
            check(r.prefill_threads == 4 && r.prefill_source == "env");
            check(r.decode_threads == 5 && r.decode_source == "env");
            std::cout << "  precedence: env wins over config/probe PASS\n";
        }
        {
            TuningProfile cfg;
            cfg.prefill_threads = 7; cfg.decode_threads = 11;
            Resolution r = resolve_threads(
                std::nullopt, std::nullopt,
                std::nullopt, std::nullopt,
                &cfg, hw, /*probe_sweeps=*/{{1,1.0e9},{2,1.9e9}});
            check(r.prefill_threads == 7 && r.prefill_source == "config");
            check(r.decode_threads == 11 && r.decode_source == "config");
            std::cout << "  precedence: config wins over probe PASS\n";
        }
        {
            Resolution r = resolve_threads(
                std::nullopt, std::nullopt,
                std::nullopt, std::nullopt,
                /*config=*/nullptr, hw, /*probe_sweeps=*/{{1,1.0e9},{2,1.9e9}});
            check(r.prefill_threads == 2 && r.prefill_source == "probe");  // smallest count >= 95% of best
            check(r.decode_threads == 2 && r.decode_source == "probe");
            std::cout << "  precedence: probe wins over default untouched PASS\n";
        }
        {
            Resolution r = resolve_threads(
                std::nullopt, std::nullopt,
                std::nullopt, std::nullopt,
                /*config=*/nullptr, hw, /*probe_sweeps=*/{});
            check(r.prefill_threads == hw.max_meaningful && r.prefill_source == "default");
            std::cout << "  precedence: default fallback PASS\n";
        }

        std::cout << "tuning tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

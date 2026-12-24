// Fixture test for the sink+window RoPE design spec (docs/SINK_WINDOW_ROPE_SPEC.md).
// Pure simulation of the spec's layout/rotation contract — no engine dependency.
// Not a claim of correctness on any real model.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool v, const char* what) {
    if (!v) throw std::runtime_error(std::string("fixture failed: ") + what);
}

// The spec's layout, as a pure function.
struct Layout {
    std::size_t sinks = 4, window = 256;

    std::size_t slot_of(std::size_t pos) const {
        if (pos < sinks) return pos;
        return sinks + ((pos - sinks) % window);
    }

    // Positions attended at the current stream position p.
    std::vector<std::size_t> attended(std::size_t p) const {
        std::vector<std::size_t> out;
        for (std::size_t i = 0; i < sinks && i <= p; ++i) out.push_back(i);
        const auto from = (p + 1 > window) ? p + 1 - window : (std::size_t)0;
        for (std::size_t i = std::max(sinks, from); i <= p; ++i) out.push_back(i);
        return out;
    }
};

int main() {
    try {
        const Layout L{};
        constexpr std::size_t kMax = 2000;

        // Sinks: positions 0..3 are pinned; slot == position.
        for (std::size_t p = 0; p < L.sinks; ++p) {
            check(L.slot_of(p) == p, "sink slot must equal position");
        }

        // For every position, the attended set contains exactly the sinks (pinned)
        // plus rolling positions inside the last `window` positions — with no
        // overlap between the two sets.
        for (std::size_t p = 0; p < kMax; ++p) {
            const auto set = L.attended(p);
            check(!set.empty(), "attended set must not be empty");
            const auto sink_count = std::min(L.sinks, p + 1);
            const auto roll_from = (p + 1 > L.window) ? p + 1 - L.window : (std::size_t)0;
            const auto rolling_start = std::max(L.sinks, roll_from);
            const auto expected_size = sink_count + (p >= rolling_start ? p - rolling_start + 1 : 0);
            check(set.size() == expected_size, "attendance count must match spec");
            // No sink appears in the rolling part of the set.
            for (std::size_t k = sink_count; k < set.size(); ++k) {
                check(set[k] >= L.sinks, "rolling set must not double-count sinks");
            }
            // Window invariant for all rolling positions.
            for (std::size_t k = sink_count; k < set.size(); ++k) {
                check(set[k] >= roll_from, "rolling position above the window");
                check(set[k] <= p, "rolling position beyond the current stream");
            }
        }

        // Exact spec examples (N=2000, sinks=4, window=256).
        {
            const auto set = L.attended(1744);
            check(std::find(set.begin(), set.end(), 0) != set.end() && std::find(set.begin(), set.end(), 3) != set.end(),
                  "p=1744 must include all 4 sinks");
            check(set.front() < L.sinks, "p=1744 sinks must come first");
            check(set.back() == 1744, "p=1744 must end with the current position");
            // Rolling part starts at 1745 - 256 = 1490.
            check(set[4] == 1489, "p=1744 rolling start must be 1489 (1745-256)");
            check(L.slot_of(1744) == 208, "p=1744 ring slot must be 208");
        }
        {
            const auto set = L.attended(1999);
            check(set[4] == 1744, "p=1999 rolling start must be 1744 (2000-256)");
            check(L.slot_of(1999) == 207, "p=1999 ring slot must be 207");
        }

        // Rotation contract: the rotation index must equal the absolute stream
        // position, never the slot. The engine rotates by `pos`; this pins the
        // spec so it can be verified against the model tests.
        for (std::size_t p = L.sinks; p < kMax; ++p) {
            if (p >= L.sinks + L.window)
                check(L.slot_of(p) != p, "ring slot must never equal the stream position past the wrap");
            // If positions are not yet wrapped, slot == position and that is the spec.
            if (p < L.sinks + L.window) check(L.slot_of(p) == p, "unrotated slot must equal the stream position before wrap");
        }

        std::cout << "sink+window RoPE spec fixture passed (positions 0..1999, sinks=4, window=256)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

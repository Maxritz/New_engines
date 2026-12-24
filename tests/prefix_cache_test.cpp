#include "engine/prefix_cache.h"
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

using engine::cpu::HybridState;
using engine::cpu::PrefixCache;

#define check(x) do { if(!(x)) throw std::runtime_error("prefix-cache test failed at line " + std::to_string(__LINE__)); } while(0)

namespace {
struct Script {
    std::size_t d, kh, vh, c, k;
    std::size_t tokens;                       // delta steps per prefix
    std::vector<std::int32_t> prefix;          // tokens consumed to reach a snapshot
    std::vector<float> q, key, v, g, beta, w, in, out, result;
    std::vector<HybridState::Snapshot> snaps;  // snaps[i] = state after i deltas + conv steps
    std::vector<HybridState::Snapshot> operator()() const;
};
}  // namespace

int main() {
    constexpr std::size_t d = 3, kh = 1, vh = 2, c = 4, k = 3;
    try {
        // deterministic inputs (no RNG)
        auto frac = [](double x) { return float(x); };
        std::vector<float> q(d, 0.2f), key(d, 0.3f), v(vh * d), g(vh, -0.1f), beta(vh, 0.6f);
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = frac(0.01 * (i + 1));
        std::vector<float> w(c * k);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = frac(0.1 * (i + 1));

        // Token prefix ids used for the cache lookup/inserts.
        std::vector<std::int32_t> tokens = {11, 22, 33, 44, 55, 66};
        const std::size_t n_total = tokens.size();

        auto make_inputs = [&](std::size_t t) {
            std::vector<float> in(c);
            for (std::size_t j = 0; j < c; ++j) in[j] = float(t * 10 + j);
            return in;
        };

        // Build the reference state and record a snapshot per position.
        HybridState A(d, kh, vh, c, k);
        std::vector<HybridState::Snapshot> snaps(n_total + 1);
        snaps[0] = A.snapshot();
        std::vector<std::pair<std::vector<float>, std::vector<float>>> inputs;
        for (std::size_t t = 0; t < n_total; ++t) {
            auto in = make_inputs(t);
            std::vector<float> out(c), result(vh * d);
            A.convolution_step(in.data(), w.data(), out.data());
            A.delta_step(q.data(), key.data(), v.data(), g.data(), beta.data(), result.data());
            inputs.emplace_back(in, out);
            snaps[t + 1] = A.snapshot();
        }

        // 2-slot cache with a generous budget.
        PrefixCache cache(2, 1u << 20);
        // Snapshot after 2 tokens (prefix tokens[0..1]).
        check(cache.store(std::vector<std::int32_t>{tokens[0], tokens[1]}, snaps[2]));
        // Snapshot after 3 tokens (prefix tokens[0..2]).
        check(cache.store(std::vector<std::int32_t>{tokens[0], tokens[1], tokens[2]}, snaps[3]));
        check(cache.size() == 2);

        // Lookup: longest prefix match should be the 3-token slot.
        auto lookup_tokens = std::vector<std::int32_t>{tokens[0], tokens[1], tokens[2], tokens[3], tokens[4]};
        auto hit_index = cache.lookup(lookup_tokens);
        check(hit_index == 1);
        check(cache.stats().hits == 1);
        check(cache.stats().misses == 0);

        // Restore into B and check the bit-identity gate before forward stepping.
        HybridState B(d, kh, vh, c, k);
        cache.restore(hit_index, B);
        check(PrefixCache::restored_bit_identical(cache.slot(hit_index), B));

        // Rollback must return the state to the stored snapshot.
        cache.rollback(hit_index, B);
        check(PrefixCache::restored_bit_identical(cache.slot(hit_index), B));

        // Roll forward from position 3 to 6 using the same deterministic inputs,
        // then compare against the source state at the same position.
        for (std::size_t t = 3; t < n_total; ++t) {
            auto in = make_inputs(t);
            std::vector<float> out(c), result(vh * d);
            B.convolution_step(in.data(), w.data(), out.data());
            B.delta_step(q.data(), key.data(), v.data(), g.data(), beta.data(), result.data());
        }
        auto B_final = B.snapshot();
        check(B_final.position == n_total);
        check(snaps[n_total].recurrent == B_final.recurrent);
        check(snaps[n_total].convolution == B_final.convolution);

        // restore-vs-recompute direction: restore a prefix snapshot and
        // confirm knowledge of its provenance — i.e. the stored prefix
        // is exactly the first tokens of the query.
        auto stored_prefix = cache.slot(hit_index).prefix;
        check(stored_prefix.size() == 3 && stored_prefix[0] == tokens[0] &&
              stored_prefix[1] == tokens[1] && stored_prefix[2] == tokens[2]);

        // Miss: prefix that matches nothing.
        std::vector<std::int32_t> miss_tokens = {999, 888, 777};
        auto miss_index = cache.lookup(miss_tokens);
        check(miss_index == static_cast<std::size_t>(-1));
        check(cache.stats().misses == 1);
        check(cache.stats().hits == 1);

        // Restores: hit restore counts; invalid-slot fails closed.
        check(cache.stats().restores >= 1);  // >=1 because we restored via rollback too
        bool out_of_range = false;
        try { cache.restore(99, B); } catch (const std::out_of_range&) { out_of_range = true; }
        check(out_of_range);

        // Eviction under capacity: a 1-slot cache holding prefix A; storing
        // prefix B must evict the old slot.
        PrefixCache small(1, 1u << 20);
        check(small.store(std::vector<std::int32_t>{tokens[0]}, snaps[1]));
        check(small.store(std::vector<std::int32_t>{tokens[3]}, snaps[4]));
        check(small.size() == 1);
        check(small.stats().stores_evicted == 1);
        check(small.stats().stores_attempted == 2);
        check(small.slot(0).prefix == std::vector<std::int32_t>{tokens[3]});

        // Byte-budget failure: a cache with too little budget refuses the store.
        PrefixCache tiny(4, 32);  // one slot is way more than 32 bytes
        check(!tiny.store(std::vector<std::int32_t>{tokens[0]}, snaps[1]));
        check(tiny.size() == 0);
        check(tiny.stats().stores_attempted == 1);
        check(tiny.stats().stores_rejected == 1);

        // Geometry mismatch: restore a snapshot built for different geometry.
        HybridState C(d, kh, vh, c, k);   // matching geometry, different instance
        HybridState D(4, kh, vh, c, k);   // different dimension
        D.convolution_step(make_inputs(0).data(), w.data(), std::vector<float>(c).data());
        // build a valid snapshot from D (different geometry) for a wrong-geometry restore
        auto D_snapshot = D.snapshot();
        PrefixCache geo(1, 1u << 20);
        check(geo.store(std::vector<std::int32_t>{1}, D_snapshot));
        bool geometry_mismatch = false;
        auto C_before = C.snapshot();
        try { geo.restore(0, C); } catch (const std::invalid_argument&) { geometry_mismatch = true; }
        check(geometry_mismatch);
        auto C_after = C.snapshot();
        check(C_after.recurrent == C_before.recurrent && C_after.convolution == C_before.convolution &&
              C_after.position == C_before.position);

        // remove(): remove a valid slot, then lookup must miss.
        PrefixCache removal(1, 1u << 20);
        check(removal.store(std::vector<std::int32_t>{tokens[0]}, snaps[1]));
        check(removal.remove(0));
        check(removal.lookup(std::vector<std::int32_t>{tokens[0]}) == static_cast<std::size_t>(-1));

        std::cout << "prefix cache tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

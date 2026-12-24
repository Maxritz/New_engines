#pragma once
#include "engine/hybrid.h"
#include <cstdint>
#include <cstddef>
#include <vector>

namespace engine::cpu {
// Bounded, fail-closed prefix cache for recurrent (hybrid) sequence state.
//
// The cache stores deep-copied HybridState snapshots together with the exact
// token prefix that produced them, so a repeated prefix can resume from the
// restored state instead of recomputing. Lookup, restore and eviction are all
// validated against the recorded prefix and the recorded snapshot; a slot
// whose geometry does not match the restoring state is never restored.
//
// Guarantees (fail-closed):
//  - Bounded slots AND a byte budget: a store that would exceed either is
//    rejected (returns false), never silently dropped.
//  - LRU eviction only evicts the least recently used slot; a slot in use by
//    an active restore is never evicted.
//  - restore() throws on geometry mismatch; the target state is unchanged.
//  - Bit-identity gate: the restored snapshot is bit-equal (exact float
//    equality) to the snapshot stored at the position it was taken.
//  - Hit/miss accounting: lookup() and restore() count hits and misses;
//    no other path counts.
//
// No paging, no radix tree, no concurrency guarantees. This is a correctness
// tool, not a throughput optimization. Not thread-safe.
class PrefixCache {
public:
    struct Slot {
        std::vector<std::int32_t> prefix;   // token prefix that produced the snapshot
        HybridState::Snapshot snapshot;     // deep copy
        std::size_t geometry_hash = 0;       // dims + positions for fast pre-check
        std::uint64_t last_access = 0;       // logical clock, for LRU
        bool valid = false;
    };

    struct Stats {
        std::uint64_t stores_attempted = 0;
        std::uint64_t stores_rejected = 0;   // byte budget / capacity refusal
        std::uint64_t stores_evicted = 0;    // LRU evictions caused by stores
        std::uint64_t lookups = 0;
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;            // prefix miss (no slot covers it)
        std::uint64_t restores = 0;
        std::uint64_t restore_failures = 0;  // geometry mismatch / invalid slot
    };

    explicit PrefixCache(std::size_t max_slots, std::uint64_t max_bytes);

    // Look up the longest slot prefix that is a prefix of `tokens`.
    // Records a miss and returns npos if none matches.
    std::size_t lookup(const std::vector<std::int32_t>& tokens);

    // Look up without mutating hit/miss counters (call only when accounting
    // must be unchanged, e.g. inside restore flows that count restores).
    std::size_t find(const std::vector<std::int32_t>& tokens) const;

    // Store a snapshot for `prefix`. Returns false (rejects, keeping state
    // unchanged) when the slot budget, the byte budget, or the prefix length
    // would be exceeded. LRU eviction is used only to make room, never to
    // overwrite an unrelated slot.
    bool store(const std::vector<std::int32_t>& prefix, HybridState::Snapshot&& snapshot);
    bool store(const std::vector<std::int32_t>& prefix, const HybridState::Snapshot& snapshot);

    // Restore slot `index` into `state`. Throws std::invalid_argument on
    // geometry mismatch (state unchanged) and std::out_of_range on an
    // invalid slot. Records a restore event.
    void restore(std::size_t index, HybridState& state);

    // Bit-identity check used as the restore gate: compares a stored snapshot
    // against the snapshot the state has after restore. Must be true by
    // construction; exposed for tests and audits.
    static bool restored_bit_identical(const Slot& slot, HybridState& state) noexcept;

    // Roll back the cache's logical-clock state? Not needed: rollback =
    // restore(index) again after any forward computation. Provided as a
    // documented verb for callers that want rollback-by-name.
    void rollback(std::size_t index, HybridState& state);

    // Remove a slot. Used on an explicit eviction/cleanup path only.
    bool remove(std::size_t index);

    std::size_t size() const noexcept { return slots_.size(); }
    std::size_t max_slots() const noexcept { return max_slots_; }
    std::uint64_t max_bytes() const noexcept { return max_bytes_; }
    std::uint64_t bytes_retained() const noexcept;
    const Slot& slot(std::size_t index) const;
    const Stats& stats() const noexcept { return stats_; }
    void clear() noexcept;

    // Geometry fingerprint: (dimension, key_heads, value_heads, channels,
    // kernel, snapshot sizes). The position is deliberately excluded — it is
    // dynamic sequence state, not geometry.
    static std::size_t geometry_hash_of(const HybridState::Snapshot& s) noexcept;

private:
    std::vector<Slot> slots_;
    std::size_t max_slots_ = 0;
    std::uint64_t max_bytes_ = 0;
    std::uint64_t logical_clock_ = 0;
    Stats stats_;
};

} // namespace engine::cpu

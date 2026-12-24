#include "engine/prefix_cache.h"
#include <limits>
#include <stdexcept>
#include <algorithm>

namespace engine::cpu {

static std::uint64_t snapshot_bytes(const HybridState::Snapshot& s) noexcept {
    // Byte cost of the snapshot contents: recurrent + convolution vectors.
    // Geometry fields are metadata and counted as negligible (64 bytes).
    return std::uint64_t(s.recurrent.size() + s.convolution.size()) * sizeof(float) + 64u;
}

static bool prefix_is_prefix(const std::vector<std::int32_t>& prefix,
                             const std::vector<std::int32_t>& tokens) noexcept {
    if (prefix.size() > tokens.size()) return false;
    for (std::size_t i = 0; i < prefix.size(); ++i)
        if (prefix[i] != tokens[i]) return false;
    return true;
}

std::size_t PrefixCache::geometry_hash_of(const HybridState::Snapshot& s) noexcept {
    // Mix the geometry fields into a 64-bit hash so a restore-time pre-check
    // can reject a wrong-geometry state before a snapshot restore is attempted.
    auto mix = [](std::size_t h, std::size_t v) {
        h ^= std::size_t(v + 0x9e3779b97f4a7c15ULL);
        h *= 0x100000001b3ULL;  // smaller prime for 64-bit determinism
        return h;
    };
    std::size_t h = 0xcbf29ce484222325ULL;
    // Geometry only: position is dynamic sequence state, NOT part of the
    // geometry fingerprint. Restoring a slot into a matching-geometry state
    // must not fail merely because B is at position 0 before the restore.
    h = mix(h, s.dimension); h = mix(h, s.key_heads); h = mix(h, s.value_heads);
    h = mix(h, s.channels); h = mix(h, s.kernel);
    h = mix(h, s.recurrent.size()); h = mix(h, s.convolution.size());
    return h;
}

PrefixCache::PrefixCache(std::size_t max_slots, std::uint64_t max_bytes)
    : max_slots_(max_slots), max_bytes_(max_bytes) {}

std::uint64_t PrefixCache::bytes_retained() const noexcept {
    std::uint64_t total = 0;
    for (const auto& slot : slots_)
        if (slot.valid) total += snapshot_bytes(slot.snapshot);
    return total;
}

static std::uint64_t slot_bytes(const PrefixCache::Slot& slot) noexcept {
    return slot.valid ? snapshot_bytes(slot.snapshot) : 0u;
}

bool PrefixCache::store(const std::vector<std::int32_t>& prefix, const HybridState::Snapshot& snapshot) {
    return store(prefix, HybridState::Snapshot(snapshot));
}

bool PrefixCache::store(const std::vector<std::int32_t>& prefix, HybridState::Snapshot&& snapshot) {
    stats_.stores_attempted++;
    if (prefix.empty()) return false;

    const std::uint64_t want = snapshot_bytes(snapshot);
    // Fail closed: a single slot larger than the budget is rejected outright.
    if (want > max_bytes_) { stats_.stores_rejected++; return false; }

    std::size_t geometry_hash = geometry_hash_of(snapshot);

    // Find an existing slot covering the exact prefix: replace its contents
    // (position-agnostic) — this is the only path allowed to reuse a slot.
    std::size_t exact_index = static_cast<std::size_t>(-1);
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (!slots_[i].valid) continue;
        if (slots_[i].prefix == prefix) { exact_index = i; break; }
    }

    std::size_t target = exact_index;
    if (target == static_cast<std::size_t>(-1)) {
        // Need a free slot or an eviction under capacity.
        if (slots_.size() < max_slots_) {
            target = slots_.size();
            slots_.emplace_back();
        } else {
            // Evict least-recently-used. Only evict if the new slot plus the
            // *remaining* cache still fits the byte budget.
            std::size_t lru_index = 0;
            std::uint64_t lru_clock = std::numeric_limits<std::uint64_t>::max();
            for (std::size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].valid && slots_[i].last_access < lru_clock) {
                    lru_clock = slots_[i].last_access; lru_index = i;
                }
            }
            const Slot& lru = slots_[lru_index];
            std::uint64_t projected = bytes_retained() - slot_bytes(lru) + want;
            if (projected > max_bytes_) {
                stats_.stores_rejected++;
                return false;  // fail closed: budget cannot be met
            }
            // Evict and reuse the LRU slot's index.
            slots_[lru_index] = Slot{};
            stats_.stores_evicted++;
            target = lru_index;
        }
    }

    // byte-budget check against current (pre-insert) usage + new slot
    const std::uint64_t after = bytes_retained() - slot_bytes(target == static_cast<std::size_t>(-1) ? Slot{} : slots_[target])
                              + want;
    if (after > max_bytes_) { stats_.stores_rejected++; return false; }

    Slot& out = slots_[target];
    out.prefix = prefix;
    out.snapshot = std::move(snapshot);
    out.geometry_hash = geometry_hash;
    out.last_access = ++logical_clock_;
    out.valid = true;
    return true;
}

std::size_t PrefixCache::find(const std::vector<std::int32_t>& tokens) const {
    if (tokens.empty()) return static_cast<std::size_t>(-1);
    std::size_t best = static_cast<std::size_t>(-1);
    std::size_t best_len = 0;
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (!slots_[i].valid) continue;
        const auto& prefix = slots_[i].prefix;
        if (prefix_is_prefix(prefix, tokens) && prefix.size() > best_len) {
            best = i; best_len = prefix.size();
        }
    }
    return best;
}

std::size_t PrefixCache::lookup(const std::vector<std::int32_t>& tokens) {
    stats_.lookups++;
    std::size_t idx = find(tokens);
    if (idx == static_cast<std::size_t>(-1)) { stats_.misses++; return idx; }
    stats_.hits++;
    logical_clock_++;
    slots_[idx].last_access = logical_clock_;
    return idx;
}

void PrefixCache::restore(std::size_t index, HybridState& state) {
    if (index >= slots_.size() || !slots_[index].valid)
        throw std::out_of_range("invalid prefix cache slot");
    const Slot& slot = slots_[index];
    // fast geometry pre-check: the stored snapshot geometry must match the state
    std::size_t stored_hash = slot.geometry_hash;
    std::size_t state_hash = geometry_hash_of(state.snapshot()); // snapshot carries the same geometry
    if (stored_hash != state_hash) {
        stats_.restore_failures++;
        throw std::invalid_argument("prefix cache slot geometry does not match state");
    }
    state.restore(slot.snapshot);
    stats_.restores++;
    // restore counts as an access
    logical_clock_++;
    slots_[index].last_access = logical_clock_;
}

void PrefixCache::rollback(std::size_t index, HybridState& state) {
    // Restoring again after forward computation is the rollback verb: it
    // returns the state to the stored snapshot, bit-identically.
    restore(index, state);
}

bool PrefixCache::remove(std::size_t index) {
    if (index >= slots_.size() || !slots_[index].valid) return false;
    slots_[index] = Slot{};
    return true;
}

const PrefixCache::Slot& PrefixCache::slot(std::size_t index) const {
    if (index >= slots_.size()) throw std::out_of_range("prefix cache slot out of range");
    return slots_[index];
}

bool PrefixCache::restored_bit_identical(const Slot& slot, HybridState& state) noexcept {
    if (!slot.valid) return false;
    auto s = state.snapshot();
    return slot.snapshot.recurrent.size() == s.recurrent.size() &&
           slot.snapshot.convolution.size() == s.convolution.size() &&
           slot.snapshot.dimension == s.dimension &&
           slot.snapshot.key_heads == s.key_heads &&
           slot.snapshot.value_heads == s.value_heads &&
           slot.snapshot.channels == s.channels &&
           slot.snapshot.kernel == s.kernel &&
           slot.snapshot.position == s.position &&
           slot.snapshot.recurrent == s.recurrent &&
           slot.snapshot.convolution == s.convolution;
}

void PrefixCache::clear() noexcept {
    slots_.clear();
    stats_ = Stats{};
    logical_clock_ = 0;
}

} // namespace engine::cpu

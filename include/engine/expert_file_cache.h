#pragma once
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <list>
#include <mutex>
#include <string>
#include <vector>
#include <unordered_map>

namespace engine::cpu {
// A synchronous CPU-side file-range cache; it does not manage
// OS page cache or GPU memory. Public operations are serialized. The file must
// remain immutable while open. Offsets are absolute byte offsets.
enum class ExpertCachePhase { Streaming, Decode };
struct ExpertFileCacheStats {
    std::uint64_t hits=0, misses=0, prefetch_hits=0, prefetch_reads=0;
    std::uint64_t file_reads=0, file_bytes=0, evictions=0;
    std::size_t resident_bytes=0, peak_resident_bytes=0;
};
class ExpertFileCache {
public:
    // budget limits logical resident payload bytes only, not vector capacity,
    // bookkeeping, transient copies, or the kernel's page cache.
    ExpertFileCache(const std::string& path, std::size_t budget);
    ExpertFileCache(const ExpertFileCache&)=delete;
    ExpertFileCache& operator=(const ExpertFileCache&)=delete;
    // Streaming hits existing entries but does not insert/promote; Decode uses LRU.
    void set_phase(ExpertCachePhase phase);
    // Priority entries (e.g. split tops) evict ordinary entries first; an
    // ordinary insert never evicts a priority entry. LRU applies within each.
    // Reads exactly the requested bytes, including on a prediction miss.
    // Zero-sized ranges are valid and do not affect cache statistics.
    std::vector<std::uint8_t> read(std::uint64_t offset, std::size_t size, bool priority=false, bool admit=true);
    // With admit=false, existing entries still hit but misses are not retained.
    // Synchronous hint. Returns false without reading in Streaming phase or if
    // the range cannot fit or protected entries prevent insertion. It never
    // changes which expert a caller requests.
    bool prefetch(std::uint64_t offset, std::size_t size, bool priority=false);
    ExpertFileCacheStats stats() const;
    void clear(); // discard entries; cumulative counters and high-water remain
private:
    struct Entry { std::uint64_t offset; std::vector<std::uint8_t> bytes; bool priority; };
    mutable std::mutex mutex_;
    std::ifstream file_;
    std::uint64_t file_size_;
    std::size_t budget_;
    ExpertCachePhase phase_=ExpertCachePhase::Decode;
    ExpertFileCacheStats stats_;
    // Two independent MRU lists preserve the original eviction policy: the
    // oldest ordinary entry is evicted before any protected entry.
    using Entries=std::list<Entry>;
    struct Key { std::uint64_t offset; std::size_t size;
        bool operator==(const Key& o) const noexcept {return offset==o.offset && size==o.size;} };
    struct KeyHash { std::size_t operator()(const Key& k) const noexcept {
        auto a=std::hash<std::uint64_t>{}(k.offset),b=std::hash<std::size_t>{}(k.size);
        return a^(b+std::size_t(0x9e3779b9)+(a<<6)+(a>>2));} };
    struct Location { bool priority; Entries::iterator node; };
    Entries ordinary_,protected_; // MRU first within each class
    std::unordered_map<Key,Location,KeyHash> index_;
    std::size_t protected_bytes_=0;
    void touch(Location& location,bool priority);
    void validate(std::uint64_t offset,std::size_t size) const;
    std::vector<std::uint8_t> read_file(std::uint64_t offset,std::size_t size);
    bool insert(std::uint64_t offset,std::vector<std::uint8_t> data,bool priority);
};
}

#pragma once
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <list>
#include <mutex>
#include <string>
#include <vector>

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
    std::vector<std::uint8_t> read(std::uint64_t offset, std::size_t size, bool priority=false);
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
    std::list<Entry> entries_; // MRU first
    void validate(std::uint64_t offset,std::size_t size) const;
    std::vector<std::uint8_t> read_file(std::uint64_t offset,std::size_t size);
    bool insert(std::uint64_t offset,std::vector<std::uint8_t> data,bool priority);
};
}

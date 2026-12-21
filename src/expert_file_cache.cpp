#include "engine/expert_file_cache.h"
#include <limits>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace engine::cpu {
ExpertFileCache::ExpertFileCache(const std::string& path,std::size_t budget)
    :file_(path,std::ios::binary|std::ios::ate),file_size_(0),budget_(budget) {
    if(!file_)throw std::runtime_error("cannot open expert file");
    const auto end=file_.tellg();if(end<0)throw std::runtime_error("cannot determine expert file size");
    file_size_=static_cast<std::uint64_t>(end);
}
void ExpertFileCache::set_phase(ExpertCachePhase phase) {
    std::lock_guard<std::mutex> lock(mutex_);
    if(phase!=ExpertCachePhase::Streaming && phase!=ExpertCachePhase::Decode)
        throw std::invalid_argument("invalid expert cache phase");
    phase_=phase;
}
void ExpertFileCache::validate(std::uint64_t offset,std::size_t size) const {
    if(offset>file_size_ || size>file_size_-offset ||
       offset>static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
       size>static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::out_of_range("expert range outside file");
}
std::vector<std::uint8_t> ExpertFileCache::read_file(std::uint64_t offset,std::size_t size) {
    std::vector<std::uint8_t> result(size);
    file_.clear();file_.seekg(static_cast<std::streamoff>(offset));
    if(!file_ || !file_.read(reinterpret_cast<char*>(result.data()),static_cast<std::streamsize>(size)))
        throw std::runtime_error("expert file read failed");
    ++stats_.file_reads;stats_.file_bytes+=size;return result;
}
bool ExpertFileCache::insert(std::uint64_t offset,std::vector<std::uint8_t> data,bool priority) {
    const auto size=data.size();
    if(!priority){std::size_t protected_bytes=0;for(const auto& entry:entries_)if(entry.priority)protected_bytes+=entry.bytes.size();
        if(protected_bytes>budget_-size)return false;}
    while(stats_.resident_bytes>budget_-size) {
        auto victim=entries_.end();
        for(auto it=entries_.end();it!=entries_.begin();){--it;if(!it->priority){victim=it;break;}}
        if(victim==entries_.end()){if(!priority)return false;victim=std::prev(entries_.end());}
        stats_.resident_bytes-=victim->bytes.size();entries_.erase(victim);++stats_.evictions;
    }
    entries_.push_front({offset,std::move(data),priority});stats_.resident_bytes+=size;
    if(stats_.resident_bytes>stats_.peak_resident_bytes)stats_.peak_resident_bytes=stats_.resident_bytes;
    return true;
}
std::vector<std::uint8_t> ExpertFileCache::read(std::uint64_t offset,std::size_t size,bool priority) {
    std::lock_guard<std::mutex> lock(mutex_);
    validate(offset,size);if(!size)return {};
    for(auto it=entries_.begin();it!=entries_.end();++it)if(it->offset==offset && it->bytes.size()==size){
        auto result=it->bytes;++stats_.hits;
        if(phase_==ExpertCachePhase::Decode){it->priority|=priority;entries_.splice(entries_.begin(),entries_,it);}
        return result;
    }
    auto result=read_file(offset,size);++stats_.misses;
    if(phase_==ExpertCachePhase::Decode && size<=budget_)insert(offset,result,priority);
    return result;
}
bool ExpertFileCache::prefetch(std::uint64_t offset,std::size_t size,bool priority) {
    std::lock_guard<std::mutex> lock(mutex_);
    validate(offset,size);if(!size)return true;
    if(phase_==ExpertCachePhase::Streaming || size>budget_)return false;
    for(auto it=entries_.begin();it!=entries_.end();++it)if(it->offset==offset && it->bytes.size()==size){
        ++stats_.prefetch_hits;it->priority|=priority;entries_.splice(entries_.begin(),entries_,it);return true;
    }
    auto data=read_file(offset,size);const bool kept=insert(offset,std::move(data),priority);++stats_.prefetch_reads;return kept;
}
ExpertFileCacheStats ExpertFileCache::stats() const {std::lock_guard<std::mutex> lock(mutex_);return stats_;}
void ExpertFileCache::clear(){std::lock_guard<std::mutex> lock(mutex_);entries_.clear();stats_.resident_bytes=0;}
}

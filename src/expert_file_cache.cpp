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
void ExpertFileCache::touch(Location& location,bool priority) {
    if(!location.priority && priority){
        protected_bytes_+=location.node->bytes.size();location.node->priority=true;
        protected_.splice(protected_.begin(),ordinary_,location.node);location.priority=true;
    } else {auto& list=location.priority?protected_:ordinary_;list.splice(list.begin(),list,location.node);}
}
bool ExpertFileCache::insert(std::uint64_t offset,std::vector<std::uint8_t> data,bool priority) {
    const auto size=data.size();
    if(!priority && protected_bytes_>budget_-size)return false;
    while(stats_.resident_bytes>budget_-size) {
        auto& list=ordinary_.empty()?protected_:ordinary_;
        if(list.empty())throw std::logic_error("cache accounting error");
        if(&list==&protected_ && !priority)return false;
        auto victim=std::prev(list.end());
        const auto bytes=victim->bytes.size();
        index_.erase(Key{victim->offset,bytes});
        if(victim->priority)protected_bytes_-=bytes;
        stats_.resident_bytes-=bytes;list.erase(victim);++stats_.evictions;
    }
    auto& list=priority?protected_:ordinary_;
    list.push_front({offset,std::move(data),priority});
    try {auto result=index_.emplace(Key{offset,size},Location{priority,list.begin()});
        if(!result.second)throw std::logic_error("duplicate cache range");
    } catch(...) {list.pop_front();throw;}
    stats_.resident_bytes+=size;if(priority)protected_bytes_+=size;
    if(stats_.resident_bytes>stats_.peak_resident_bytes)stats_.peak_resident_bytes=stats_.resident_bytes;
    return true;
}
std::vector<std::uint8_t> ExpertFileCache::read(std::uint64_t offset,std::size_t size,bool priority,bool admit) {
    std::lock_guard<std::mutex> lock(mutex_);
    validate(offset,size);if(!size)return {};
    auto it=index_.find(Key{offset,size});
    if(it!=index_.end()){
        auto result=it->second.node->bytes;++stats_.hits;
        if(phase_==ExpertCachePhase::Decode)touch(it->second,priority);
        return result;
    }
    auto result=read_file(offset,size);++stats_.misses;
    if(admit && phase_==ExpertCachePhase::Decode && size<=budget_)insert(offset,result,priority);
    return result;
}
bool ExpertFileCache::prefetch(std::uint64_t offset,std::size_t size,bool priority) {
    std::lock_guard<std::mutex> lock(mutex_);
    validate(offset,size);if(!size)return true;
    if(phase_==ExpertCachePhase::Streaming || size>budget_)return false;
    auto it=index_.find(Key{offset,size});
    if(it!=index_.end()){
        ++stats_.prefetch_hits;touch(it->second,priority);return true;
    }
    auto data=read_file(offset,size);const bool kept=insert(offset,std::move(data),priority);++stats_.prefetch_reads;return kept;
}
ExpertFileCacheStats ExpertFileCache::stats() const {std::lock_guard<std::mutex> lock(mutex_);return stats_;}
void ExpertFileCache::clear(){std::lock_guard<std::mutex> lock(mutex_);ordinary_.clear();protected_.clear();index_.clear();protected_bytes_=0;stats_.resident_bytes=0;}
}

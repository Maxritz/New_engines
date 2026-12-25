#include "engine/expert_file_cache.h"
#include <cerrno>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace engine::cpu {
ExpertFileCache::ExpertFileCache(const std::string& path,std::size_t budget)
#if defined(__unix__) || defined(__APPLE__)
    :fd_(-1),file_size_(0),budget_(budget) {
    fd_=::open(path.c_str(),O_RDONLY);
    if(fd_<0)throw std::runtime_error("cannot open expert file");
    struct stat st{};
    if(::fstat(fd_,&st)!=0 || st.st_size<0){
        ::close(fd_);fd_=-1;
        throw std::runtime_error("cannot determine expert file size");
    }
    file_size_=static_cast<std::uint64_t>(st.st_size);
}
#else
    :file_(path,std::ios::binary|std::ios::ate),file_size_(0),budget_(budget) {
    if(!file_)throw std::runtime_error("cannot open expert file");
    const auto end=file_.tellg();if(end<0)throw std::runtime_error("cannot determine expert file size");
    file_size_=static_cast<std::uint64_t>(end);
}
#endif
ExpertFileCache::~ExpertFileCache() {
#if defined(__unix__) || defined(__APPLE__)
    if(fd_>=0)::close(fd_);
#endif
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
void ExpertFileCache::read_raw(std::uint64_t offset,std::size_t size,std::uint8_t* dst) {
#if defined(__unix__) || defined(__APPLE__)
    std::size_t done=0;
    while(done<size) {
        const ssize_t n=::pread(fd_,dst+done,size-done,static_cast<off_t>(offset+done));
        if(n<0){
            if(errno==EINTR)continue;
            throw std::runtime_error("expert file read failed");
        }
        if(n==0)throw std::runtime_error("expert file read failed");
        done+=static_cast<std::size_t>(n);
    }
#else
    std::lock_guard<std::mutex> lock(mutex_);
    file_.clear();file_.seekg(static_cast<std::streamoff>(offset));
    if(!file_ || !file_.read(reinterpret_cast<char*>(dst),static_cast<std::streamsize>(size)))
        throw std::runtime_error("expert file read failed");
#endif
}
ExpertFileCache::BytesPtr ExpertFileCache::read_file(std::uint64_t offset,std::size_t size) {
    auto result=std::make_shared<Bytes>(size);
    read_raw(offset,size,result->data());
    return result;
}
void ExpertFileCache::touch(Location& location,bool priority) {
    if(!location.priority && priority){
        protected_bytes_+=location.node->bytes->size();location.node->priority=true;
        protected_.splice(protected_.begin(),ordinary_,location.node);location.priority=true;
    } else {auto& list=location.priority?protected_:ordinary_;list.splice(list.begin(),list,location.node);}
}
bool ExpertFileCache::insert(std::uint64_t offset,BytesPtr data,bool priority) {
    const auto size=data->size();
    const Key key{offset,size};
    auto existing=index_.find(key);
    if(existing!=index_.end()){touch(existing->second,priority);return true;}
    if(!priority && protected_bytes_>budget_-size)return false;
    while(stats_.resident_bytes>budget_-size) {
        auto& list=ordinary_.empty()?protected_:ordinary_;
        if(list.empty())throw std::logic_error("cache accounting error");
        if(&list==&protected_ && !priority)return false;
        auto victim=std::prev(list.end());
        const auto bytes=victim->bytes->size();
        index_.erase(Key{victim->offset,bytes});
        if(victim->priority)protected_bytes_-=bytes;
        stats_.resident_bytes-=bytes;list.erase(victim);++stats_.evictions;
    }
    auto& list=priority?protected_:ordinary_;
    list.push_front({offset,std::move(data),priority});
    try {auto result=index_.emplace(key,Location{priority,list.begin()});
        if(!result.second)throw std::logic_error("duplicate cache range");
    } catch(...) {list.pop_front();throw;}
    stats_.resident_bytes+=size;if(priority)protected_bytes_+=size;
    if(stats_.resident_bytes>stats_.peak_resident_bytes)stats_.peak_resident_bytes=stats_.resident_bytes;
    return true;
}
ExpertFileCache::BytesPtr ExpertFileCache::read_view(std::uint64_t offset,std::size_t size,bool priority,bool admit) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        validate(offset,size);
        if(!size){static const auto empty=std::make_shared<const Bytes>();return empty;}
        auto it=index_.find(Key{offset,size});
        if(it!=index_.end()){
            auto result=it->second.node->bytes;++stats_.hits;
            if(phase_==ExpertCachePhase::Decode)touch(it->second,priority);
            return result;
        }
    }
    // Unlocked pread() allows concurrent cache misses to overlap I/O.
    auto data=read_file(offset,size);
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.file_reads;stats_.file_bytes+=size;
    auto it=index_.find(Key{offset,size});
    if(it!=index_.end()){
        ++stats_.misses;
        if(phase_==ExpertCachePhase::Decode)touch(it->second,priority);
        return it->second.node->bytes;
    }
    ++stats_.misses;
    if(admit && phase_==ExpertCachePhase::Decode && size<=budget_)insert(offset,data,priority);
    return data;
}
void ExpertFileCache::read_into(std::uint64_t offset,std::size_t size,std::uint8_t* dst,bool priority,bool admit) {
    bool should_admit=false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        validate(offset,size);
        if(!size)return;
        if(!dst)throw std::invalid_argument("null expert cache destination");
        auto it=index_.find(Key{offset,size});
        if(it!=index_.end()){
            auto held=it->second.node->bytes;++stats_.hits;
            if(phase_==ExpertCachePhase::Decode)touch(it->second,priority);
            std::memcpy(dst,held->data(),size);
            return;
        }
        should_admit=admit && phase_==ExpertCachePhase::Decode && size<=budget_;
    }
    if(!should_admit){
        // Direct single-copy read into caller buffer: avoids an extra heap alloc and memcpy.
        read_raw(offset,size,dst);
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.file_reads;stats_.file_bytes+=size;++stats_.misses;
        return;
    }
    auto data=read_file(offset,size);
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.file_reads;stats_.file_bytes+=size;++stats_.misses;
    auto it=index_.find(Key{offset,size});
    if(it!=index_.end()){
        auto held=it->second.node->bytes;
        if(phase_==ExpertCachePhase::Decode)touch(it->second,priority);
        std::memcpy(dst,held->data(),size);
        return;
    }
    if(phase_==ExpertCachePhase::Decode && size<=budget_)insert(offset,data,priority);
    std::memcpy(dst,data->data(),size);
}
ExpertFileCache::Bytes ExpertFileCache::read(std::uint64_t offset,std::size_t size,bool priority,bool admit) {
    auto view=read_view(offset,size,priority,admit);
    return *view;
}
bool ExpertFileCache::prefetch(std::uint64_t offset,std::size_t size,bool priority) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        validate(offset,size);if(!size)return true;
        if(phase_==ExpertCachePhase::Streaming || size>budget_)return false;
        auto it=index_.find(Key{offset,size});
        if(it!=index_.end()){
            ++stats_.prefetch_hits;touch(it->second,priority);return true;
        }
    }
    auto data=read_file(offset,size);
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.file_reads;stats_.file_bytes+=size;
    if(phase_==ExpertCachePhase::Streaming || size>budget_){++stats_.prefetch_reads;return false;}
    auto it=index_.find(Key{offset,size});
    if(it!=index_.end()){++stats_.prefetch_reads;touch(it->second,priority);return true;}
    const bool kept=insert(offset,std::move(data),priority);++stats_.prefetch_reads;return kept;
}
ExpertFileCacheStats ExpertFileCache::stats() const {std::lock_guard<std::mutex> lock(mutex_);return stats_;}
void ExpertFileCache::clear(){std::lock_guard<std::mutex> lock(mutex_);ordinary_.clear();protected_.clear();index_.clear();protected_bytes_=0;stats_.resident_bytes=0;}
}

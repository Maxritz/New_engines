#include "engine/microbatch.h"
#include <algorithm>
#include <stdexcept>

namespace engine::cpu {
MicrobatchScheduler::MicrobatchScheduler(LlamaModel& model, std::size_t max_pending, std::size_t max_batch)
    : model_(model), max_pending_(max_pending), max_batch_(max_batch) {
    if(!max_pending || !max_batch || max_batch>max_pending) throw std::invalid_argument("invalid microbatch bounds");
}
void MicrobatchScheduler::enqueue(SequenceToken request) {
    if(pending_.size()>=max_pending_) throw std::length_error("microbatch queue full");
    if(request.token<0 || std::size_t(request.token)>=model_.vocab_size()) throw std::out_of_range("invalid token");
    (void)model_.sequence_position(request.sequence_id);
    const auto inserted=ids_.insert(request.sequence_id);
    if(!inserted.second) throw std::invalid_argument("sequence already queued");
    try { pending_.push_back(request); } catch(...) { ids_.erase(inserted.first); throw; }
}
bool MicrobatchScheduler::cancel(std::uint64_t id) {
    for(auto it=pending_.begin();it!=pending_.end();++it) if(it->sequence_id==id) {
        pending_.erase(it); ids_.erase(id); return true;
    }
    return false;
}
MicrobatchScheduler::Result MicrobatchScheduler::flush() {
    Result result;
    const auto count=std::min(max_batch_,pending_.size());
    if(!count) return result;
    result.requests.reserve(count);
    for(std::size_t i=0;i<count;++i) result.requests.push_back(pending_[i]);
    result.logits=model_.decode_sequences(result.requests);
    for(std::size_t i=0;i<count;++i) { ids_.erase(pending_.front().sequence_id); pending_.pop_front(); }
    return result;
}
}

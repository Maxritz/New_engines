#include "engine/speculative.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace engine::cpu {
static std::int32_t greedy(const std::vector<float>& logits) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(),logits.end())-logits.begin());
}
std::vector<GreedyVerification> verify_greedy_drafts(LlamaModel& model,const std::vector<GreedyDraft>& drafts) {
    if(drafts.empty())throw std::invalid_argument("empty draft batch");
    const auto vocab=model.vocab_size();
    if(!vocab || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()))throw std::invalid_argument("unsupported vocabulary size");
    std::unordered_set<std::uint64_t> ids;ids.reserve(drafts.size());
    std::vector<std::size_t> starts;starts.reserve(drafts.size());
    std::vector<GreedyVerification> results;results.reserve(drafts.size());
    for(const auto& d:drafts) {
        if(!ids.insert(d.sequence_id).second)throw std::invalid_argument("duplicate draft sequence");
        starts.push_back(model.sequence_position(d.sequence_id));
        if(d.next_logits.size()!=vocab)throw std::invalid_argument("invalid draft logits size");
        for(float x:d.next_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite draft logits");
        for(auto t:d.tokens)if(t<0 || std::size_t(t)>=vocab)throw std::out_of_range("draft token out of range");
        results.push_back({0,greedy(d.next_logits),d.next_logits});
    }
    std::vector<SequenceToken> batch;batch.reserve(drafts.size());
    std::vector<std::size_t> indices;indices.reserve(drafts.size());
    try {
        for(;;) {
            batch.clear();indices.clear();
            for(std::size_t i=0;i<drafts.size();++i) {
                const auto n=results[i].accepted;
                if(n<drafts[i].tokens.size() && drafts[i].tokens[n]==results[i].next_token) {
                    batch.push_back({drafts[i].sequence_id,drafts[i].tokens[n]});indices.push_back(i);
                }
            }
            if(batch.empty())break;
            auto logits=model.decode_sequences(batch);
            for(std::size_t j=0;j<indices.size();++j) {
                auto& r=results[indices[j]];
                r.next_logits=std::move(logits[j]);++r.accepted;r.next_token=greedy(r.next_logits);
            }
        }
    } catch(...) {
        for(std::size_t i=0;i<drafts.size();++i)model.rewind_sequence(drafts[i].sequence_id,starts[i]);
        throw;
    }
    return results;
}
}

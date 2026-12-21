#include "engine/prompt_lookup.h"
#include "engine/speculative.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::cpu {
namespace {
void validate_options(const PromptLookupOptions& o) {
    if(!o.min_ngram || o.min_ngram>o.max_ngram || o.max_ngram>64 || o.max_draft>64 || !o.search_tokens || o.search_tokens>1000000)
        throw std::invalid_argument("invalid prompt lookup options");
}
std::int32_t argmax(const std::vector<float>& logits) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(),logits.end())-logits.begin());
}
}
PromptLookupGovernor::PromptLookupGovernor(std::size_t max_depth) {
    if(max_depth>64)throw std::invalid_argument("lookup governor depth exceeds 64");
    samples_.resize(max_depth+1);
}
std::size_t PromptLookupGovernor::choose() {
    const auto n=samples_.size();
    for(std::size_t i=0;i<n;++i)if(!samples_[i].count){++choices_;return i;}
    const auto call=choices_++;
    if(call%32==0)return (call/32)%n;
    std::size_t best=0;
    for(std::size_t i=1;i<n;++i)if(samples_[i].tokens/samples_[i].ns>samples_[best].tokens/samples_[best].ns)best=i;
    return best;
}
void PromptLookupGovernor::observe(std::size_t depth,std::size_t committed,std::uint64_t elapsed_ns) {
    if(depth>=samples_.size() || !committed || !elapsed_ns)throw std::invalid_argument("invalid lookup governor sample");
    auto& s=samples_[depth];s.tokens+=committed;s.ns+=elapsed_ns;
    if(s.count!=std::numeric_limits<std::uint64_t>::max())++s.count;
}
std::uint64_t PromptLookupGovernor::observations(std::size_t depth) const {
    if(depth>=samples_.size())throw std::out_of_range("invalid lookup governor depth");return samples_[depth].count;
}
std::vector<std::int32_t> prompt_lookup_draft(const std::vector<std::int32_t>& history,
    const PromptLookupOptions& options,std::size_t depth) {
    validate_options(options);
    if(depth>options.max_draft)throw std::invalid_argument("lookup depth exceeds configured maximum");
    if(!depth || history.size()<=options.min_ngram)return {};
    const auto size=history.size();
    const auto max_n=std::min(options.max_ngram,size-1);
    for(std::size_t n=max_n;;--n){
        const auto suffix=size-n;
        const auto begin=suffix>options.search_tokens?suffix-options.search_tokens:0;
        // Exclude the suffix itself; the nearest earlier match wins.
        for(std::size_t pos=suffix;pos>begin;){--pos;
            if(std::equal(history.begin()+pos,history.begin()+pos+n,history.begin()+suffix)){
                const auto start=pos+n,available=size-start,take=std::min(depth,available);
                return {history.begin()+start,history.begin()+start+take};
            }
        }
        if(n==options.min_ngram)break;
    }
    return {};
}
PromptLookupResult prompt_lookup_generate(LlamaModel& model,std::vector<std::int32_t>& history,
    std::vector<float>& next_logits,std::size_t max_tokens,const std::vector<std::int32_t>& stop_tokens,
    const PromptLookupOptions& options,PromptLookupGovernor* governor) {
    validate_options(options);
    const auto vocab=model.vocab_size(),start=model.position();
    if(!vocab || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()) || next_logits.size()!=vocab || history.size()!=start)
        throw std::invalid_argument("invalid lookup model state");
    if(governor && governor->max_depth()!=options.max_draft)throw std::invalid_argument("lookup governor depth mismatch");
    if(start>model.context_size() || max_tokens>model.context_size()-start)throw std::invalid_argument("lookup exceeds remaining context");
    for(auto x:next_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite lookup logits");
    for(auto token:history)if(token<0 || std::size_t(token)>=vocab)throw std::out_of_range("history token out of range");
    for(auto token:stop_tokens)if(token<0 || std::size_t(token)>=vocab)throw std::out_of_range("stop token out of range");
    PromptLookupResult out;
    if(!max_tokens)return out;
    auto local_history=history;auto logits=next_logits;
    auto local_governor=governor?*governor:PromptLookupGovernor(options.max_draft);
    auto is_stop=[&](std::int32_t t){return std::find(stop_tokens.begin(),stop_tokens.end(),t)!=stop_tokens.end();};
    try {
        while(out.tokens.size()<max_tokens && !out.stopped){
            const auto begin=std::chrono::steady_clock::now();const auto before=out.tokens.size();
            const auto requested=governor?local_governor.choose():options.max_draft;
            const auto depth=std::min(requested,max_tokens-before);
            auto proposal=prompt_lookup_draft(local_history,options,depth);
            auto stop=std::find_if(proposal.begin(),proposal.end(),is_stop);
            if(stop!=proposal.end())proposal.erase(stop+1,proposal.end());
            out.proposed+=proposal.size();++out.steps;
            auto commit=[&](std::int32_t token){logits=model.decode(token);local_history.push_back(token);out.tokens.push_back(token);out.stopped=is_stop(token);};
            if(options.batched_verify && !proposal.empty()){
                ++out.verification_calls;
                auto result=verify_greedy_draft_batched(model,proposal,logits);
                for(std::size_t i=0;i<result.accepted;++i){local_history.push_back(proposal[i]);out.tokens.push_back(proposal[i]);}
                out.accepted+=result.accepted;logits=std::move(result.next_logits);
                if(result.accepted && is_stop(proposal[result.accepted-1]))out.stopped=true;
                if(!out.stopped && out.tokens.size()<max_tokens)commit(result.next_token);
            } else {
                bool rejected=false;
                for(auto token:proposal){const auto actual=argmax(logits);if(actual!=token){commit(actual);rejected=true;break;}
                    commit(token);++out.accepted;if(out.stopped)break;}
                if(!rejected && !out.stopped && out.tokens.size()<max_tokens)commit(argmax(logits));
            }
            if(governor){auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();
                local_governor.observe(depth,out.tokens.size()-before,static_cast<std::uint64_t>(std::max<std::int64_t>(1,elapsed)));}
        }
    } catch(...){model.rewind(start);throw;}
    history.swap(local_history);next_logits.swap(logits);if(governor)*governor=std::move(local_governor);return out;
}
}

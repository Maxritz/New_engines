#include "engine/speculative.h"
#include "engine/sampling_primitives.h"
#include "engine/parallel_speculative.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace engine::cpu {
namespace {
// Temporarily multiplex the draft route observer, preserving the caller's
// observer and exception behavior. Hints are advisory and never change the
// target router; mismatched MoE topology safely disables this optimization.
struct DraftLookaheadScope {
    LlamaModel& draft;LlamaModel& target;MoeRouteObserver original;void* user;bool active;
    DraftLookaheadScope(LlamaModel& d,LlamaModel& t):draft(d),target(t),original(d.moe_route_observer()),user(d.moe_route_observer_user()),
        active(t.draft_expert_lookahead_enabled() && d.moe_expert_count() && d.moe_expert_count()==t.moe_expert_count() && d.moe_layer_count()==t.moe_layer_count()) {
        if(active)draft.set_moe_route_observer(observe,this);
    }
    ~DraftLookaheadScope(){if(active)draft.set_moe_route_observer(original,user);}
    static void observe(void* p,std::size_t layer,const std::size_t* ids,std::size_t n,std::size_t used){
        auto& self=*static_cast<DraftLookaheadScope*>(p);
        if(self.original)self.original(self.user,layer,ids,n,used);
        try{std::vector<std::size_t> selected;selected.reserve(std::min<std::size_t>(64,n*used));
            for(std::size_t i=0;i<n*used && selected.size()<64;++i)
                if(std::find(selected.begin(),selected.end(),ids[i])==selected.end())selected.push_back(ids[i]);
            self.target.prefetch_moe_experts(layer,selected);
        }catch(const std::exception&){/* Hint failures must not alter sampling. */}
    }
};
std::vector<std::vector<float>> draft_sequences_with_hints(LlamaModel& target,LlamaModel& draft,const std::vector<SequenceToken>& batch){
    DraftLookaheadScope scope(draft,target);return draft.decode_sequences(batch);
}
std::vector<float> draft_token_with_hints(LlamaModel& target,LlamaModel& draft,std::int32_t token){
    DraftLookaheadScope scope(draft,target);return draft.decode(token);
}
}
GreedyTreeVerification verify_greedy_tree_serial(LlamaModel& model,
    const std::vector<GreedyTreeNode>& nodes,const std::vector<float>& next_logits) {
    const auto vocab=model.vocab_size(), start=model.position();
    if (!vocab || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()) || next_logits.size()!=vocab || nodes.size()>4096 || start>model.context_size())
        throw std::invalid_argument("invalid greedy tree state");
    for(float v:next_logits)if(!std::isfinite(v))throw std::invalid_argument("non-finite greedy tree logits");
    std::vector<std::vector<std::pair<std::int32_t,std::size_t>>> children(nodes.size()+1);
    std::vector<std::size_t> depths(nodes.size());
    for(std::size_t i=0;i<nodes.size();++i){
        const auto& n=nodes[i];
        if(n.parent!=tree_root && n.parent>=i)throw std::invalid_argument("invalid greedy tree parent");
        if(n.token<0 || std::size_t(n.token)>=vocab)throw std::out_of_range("greedy tree token out of range");
        depths[i]=n.parent==tree_root?1:depths[n.parent]+1;
        if(depths[i]>model.context_size()-start)throw std::invalid_argument("greedy tree exceeds context");
        children[n.parent==tree_root?0:n.parent+1].emplace_back(n.token,i);
    }
    for(auto& siblings:children){
        std::sort(siblings.begin(),siblings.end());
        for(std::size_t i=1;i<siblings.size();++i)if(siblings[i-1].first==siblings[i].first)throw std::invalid_argument("duplicate greedy tree sibling");
    }
    GreedyTreeVerification out;out.next_logits=next_logits;
    std::size_t parent=0;
    try {
        for(;;){
            out.next_token=static_cast<std::int32_t>(std::max_element(out.next_logits.begin(),out.next_logits.end())-out.next_logits.begin());
            const auto& siblings=children[parent];
            auto it=std::lower_bound(siblings.begin(),siblings.end(),std::make_pair(out.next_token,std::size_t(0)));
            if(it==siblings.end() || it->first!=out.next_token)break;
            const auto index=it->second;
            out.next_logits=model.decode(nodes[index].token);
            out.accepted_nodes.push_back(index);parent=index+1;
        }
    } catch(...) {model.rewind(start);throw;}
    return out;
}
static std::int32_t greedy(const std::vector<float>& logits) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(),logits.end())-logits.begin());
}
namespace {
void uniform_valid(double u) {if(!std::isfinite(u) || u<0 || u>=1)throw std::invalid_argument("uniform outside [0,1)");}
double prob_total(const std::vector<double>& x) {
    if(x.empty() || x.size()-1>std::size_t(std::numeric_limits<std::int32_t>::max()))throw std::invalid_argument("invalid probability size");
    double sum=0;for(double v:x){if(!std::isfinite(v) || v<0)throw std::invalid_argument("invalid probability");sum+=v;}
    if(!std::isfinite(sum) || std::abs(sum-1)>1e-9)throw std::invalid_argument("probabilities must sum to one");return sum;
}
std::int32_t sample_weights(const std::vector<double>& weights,double total,double u){
    uniform_valid(u);if(!(total>0) || !std::isfinite(total))throw std::runtime_error("empty sampling distribution");
    double threshold=u*total,cumulative=0;std::int32_t last=-1;
    for(std::size_t i=0;i<weights.size();++i)if(weights[i]>0){last=static_cast<std::int32_t>(i);cumulative+=weights[i];if(threshold<cumulative)return last;}
    if(last<0)throw std::runtime_error("empty sampling distribution");return last;
}
std::vector<double> softmax_prob(const float* logits,std::size_t n){
    const float max=finite_max_logits(logits,n);
    std::vector<double> p(n);double sum=0;for(std::size_t i=0;i<n;++i){p[i]=std::exp(double(logits[i])-double(max));sum+=p[i];}for(auto& x:p)x/=sum;return p;
}
}
SpeculativeDecision speculative_sample_decision(const std::vector<double>& p,const std::vector<double>& q,std::int32_t token,double accept_u,double replacement_u) {
    if(p.size()!=q.size() || token<0 || std::size_t(token)>=p.size())throw std::invalid_argument("invalid proposal token or shape");
    uniform_valid(accept_u);uniform_valid(replacement_u);const auto ps=prob_total(p),qs=prob_total(q);auto at=std::size_t(token);
    if(q[at]==0)throw std::invalid_argument("proposal token has zero probability");
    if(accept_u<std::min(1.0,(p[at]/ps)/(q[at]/qs)))return {true,token};
    std::vector<double> residual(p.size());double total=0;
    for(std::size_t i=0;i<p.size();++i){residual[i]=std::max(0.0,p[i]/ps-q[i]/qs);total+=residual[i];}
    return {false,sample_weights(residual,total,replacement_u)};
}
namespace {
// q has already been validated; logits are checked while finding the maximum.
SpeculativeDecision logits_decision(const float* logits,std::size_t n,const std::vector<double>& q,
        double qs,std::int32_t token,double accept_u,double replacement_u) {
    const float maximum=finite_max_logits(logits,n);
    double sum=0;for(std::size_t i=0;i<n;++i)sum+=std::exp(double(logits[i])-double(maximum));
    const double proposed=std::exp(double(logits[token])-double(maximum));
    // Algebraically u < p(token)/q(token). q is strictly positive at token.
    if(accept_u*(q[token]/qs)*sum<proposed)return {true,token};
    std::vector<double> residual(n);double total=0;
    for(std::size_t i=0;i<n;++i){residual[i]=std::max(0.0,std::exp(double(logits[i])-double(maximum))/sum-q[i]/qs);total+=residual[i];}
    return {false,sample_weights(residual,total,replacement_u)};
}
}
SpeculativeDecision speculative_sample_logits_decision(const std::vector<float>& logits,
    const std::vector<double>& q,std::int32_t token,double accept_u,double replacement_u) {
    if(logits.size()!=q.size() || token<0 || std::size_t(token)>=q.size())throw std::invalid_argument("invalid proposal token or shape");
    uniform_valid(accept_u);uniform_valid(replacement_u);const auto qs=prob_total(q);
    if(q[token]==0)throw std::invalid_argument("proposal token has zero probability");
    return logits_decision(logits.data(),logits.size(),q,qs,token,accept_u,replacement_u);
}
std::vector<SpeculativeStep> speculative_stream_step(LlamaModel& target,LlamaModel& draft,
    std::vector<SpeculativeStream>& streams,std::size_t max_draft,
    const std::vector<std::int32_t>& stop_tokens,std::mt19937_64& rng) {
    if(&target==&draft || streams.empty() || max_draft==std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("invalid speculative scheduler arguments");
    const auto vocab=target.vocab_size();
    if(!vocab || vocab!=draft.vocab_size() || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("incompatible vocabularies");
    for(auto t:stop_tokens)if(t<0 || std::size_t(t)>=vocab)throw std::invalid_argument("invalid stop token");
    std::unordered_set<std::uint64_t> ids;std::vector<std::size_t> starts;
    for(const auto& s:streams){
        if(!ids.insert(s.sequence_id).second)throw std::invalid_argument("duplicate stream");
        auto a=target.sequence_position(s.sequence_id),b=draft.sequence_position(s.sequence_id);
        if(a!=b)throw std::invalid_argument("stream lengths differ");starts.push_back(a);
        if(s.target_logits.size()!=vocab || s.draft_logits.size()!=vocab)throw std::invalid_argument("invalid stream logits");
        for(float x:s.target_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite target logits");
        for(float x:s.draft_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite draft logits");
    }
    auto local=streams;auto gen=rng;std::uniform_real_distribution<double> uniform(0.0,1.0);
    std::vector<SpeculativeStep> out(streams.size());std::vector<bool> done(streams.size(),false);
    try {
        for(std::size_t depth=0;depth<=max_draft;++depth){
            std::vector<SequenceToken> batch;std::vector<std::size_t> index;
            for(std::size_t i=0;i<local.size();++i)if(!done[i]){
                std::int32_t token;
                if(depth==max_draft){auto p=softmax_prob(local[i].target_logits.data(),vocab);token=sample_weights(p,1.0,uniform(gen));done[i]=true;}
                else {
                    auto q=softmax_prob(local[i].draft_logits.data(),vocab);
                    auto proposed=sample_weights(q,1.0,uniform(gen));
                    auto decision=speculative_sample_logits_decision(local[i].target_logits,q,proposed,uniform(gen),uniform(gen));
                    token=decision.token;if(decision.accepted)++out[i].accepted;else done[i]=true;
                }
                out[i].tokens.push_back(token);
                if(std::find(stop_tokens.begin(),stop_tokens.end(),token)!=stop_tokens.end())out[i].stopped=done[i]=true;
                batch.push_back({local[i].sequence_id,token});index.push_back(i);
            }
            if(batch.empty())break;
            auto t=target.decode_sequences(batch);auto d=draft_sequences_with_hints(target,draft,batch);
            for(std::size_t j=0;j<index.size();++j){local[index[j]].target_logits=std::move(t[j]);local[index[j]].draft_logits=std::move(d[j]);}
        }
        streams.swap(local);rng=gen;return out;
    } catch(...){
        for(std::size_t i=0;i<streams.size();++i){target.rewind_sequence(streams[i].sequence_id,starts[i]);draft.rewind_sequence(streams[i].sequence_id,starts[i]);}
        throw;
    }
}
std::vector<SpeculativeStep> speculative_stream_step_fused(LlamaModel& target,LlamaModel& draft,
    std::vector<SpeculativeStream>& streams,std::size_t max_draft,
    const std::vector<std::int32_t>& stop_tokens,std::mt19937_64& rng,ThreadPool& pool) {
    if(&target==&draft || streams.empty() || max_draft==std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("invalid fused stream arguments");
    const auto vocab=target.vocab_size();
    if(!vocab || vocab!=draft.vocab_size() || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()))throw std::invalid_argument("incompatible vocabularies");
    for(auto t:stop_tokens)if(t<0 || std::size_t(t)>=vocab)throw std::invalid_argument("invalid stop token");
    auto is_stop=[&](std::int32_t t){return std::find(stop_tokens.begin(),stop_tokens.end(),t)!=stop_tokens.end();};
    std::unordered_set<std::uint64_t> ids;std::vector<std::size_t> starts;starts.reserve(streams.size());
    for(const auto& s:streams){if(!ids.insert(s.sequence_id).second)throw std::invalid_argument("duplicate stream");
        auto a=target.sequence_position(s.sequence_id),b=draft.sequence_position(s.sequence_id);
        if(a!=b)throw std::invalid_argument("stream lengths differ");starts.push_back(a);
        if(s.target_logits.size()!=vocab || s.draft_logits.size()!=vocab)throw std::invalid_argument("invalid stream logits");
        for(float x:s.target_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite target logits");
        for(float x:s.draft_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite draft logits");}
    struct Work {std::vector<std::int32_t> tokens;std::vector<PreparedProposal> q;std::vector<double> uniforms;
        std::vector<std::vector<float>> draft_after;std::vector<float> target_flat;bool stopped=false;};
    auto local=streams;auto gen=rng;std::uniform_real_distribution<double> uniform(0.,1.);
    std::vector<Work> work(streams.size());std::vector<SpeculativeStep> out(streams.size());
    try {
        for(std::size_t depth=0;depth<max_draft;++depth){
            std::vector<SequenceToken> batch;std::vector<std::size_t> indices;
            for(std::size_t i=0;i<local.size();++i)if(!work[i].stopped){
                auto q=softmax_prob(local[i].draft_logits.data(),vocab);auto token=sample_weights(q,1.,uniform(gen));
                work[i].tokens.push_back(token);work[i].q.emplace_back(std::move(q));work[i].uniforms.push_back(uniform(gen));
                work[i].stopped=is_stop(token);batch.push_back({local[i].sequence_id,token});indices.push_back(i);
            }
            if(batch.empty())break;
            auto logits=draft_sequences_with_hints(target,draft,batch);
            for(std::size_t j=0;j<indices.size();++j){auto i=indices[j];local[i].draft_logits=std::move(logits[j]);work[i].draft_after.push_back(local[i].draft_logits);}
        }
        std::vector<SequenceTokens> chunks;for(std::size_t i=0;i<local.size();++i)if(!work[i].tokens.empty())chunks.push_back({local[i].sequence_id,work[i].tokens});
        if(!chunks.empty()){
            auto rows=target.prefill_sequences_all_logits(chunks);std::size_t row=0;
            for(auto& w:work)for(std::size_t j=0;j<w.tokens.size();++j){w.target_flat.insert(w.target_flat.end(),rows[row].begin(),rows[row].end());++row;}
        }
        std::vector<SequenceToken> commit;std::vector<std::size_t> commit_index;
        for(std::size_t i=0;i<local.size();++i){auto& w=work[i];
            auto decision=parallel_sampled_decisions(streams[i].target_logits,w.target_flat,w.tokens,w.q,w.uniforms,uniform(gen),pool);
            const auto accepted=decision.accepted;out[i].accepted=accepted;out[i].tokens.assign(w.tokens.begin(),w.tokens.begin()+accepted);
            target.rewind_sequence(local[i].sequence_id,starts[i]+accepted);draft.rewind_sequence(local[i].sequence_id,starts[i]+accepted);
            if(accepted){local[i].target_logits.assign(w.target_flat.begin()+(accepted-1)*vocab,w.target_flat.begin()+accepted*vocab);local[i].draft_logits=w.draft_after[accepted-1];}
            else {local[i].target_logits=streams[i].target_logits;local[i].draft_logits=streams[i].draft_logits;}
            if(accepted && is_stop(out[i].tokens.back()))out[i].stopped=true;
            else {out[i].tokens.push_back(decision.next_token);out[i].stopped=is_stop(decision.next_token);commit.push_back({local[i].sequence_id,decision.next_token});commit_index.push_back(i);}
        }
        if(!commit.empty()){
            auto p=target.decode_sequences(commit);auto q=draft.decode_sequences(commit);
            for(std::size_t j=0;j<commit_index.size();++j){auto i=commit_index[j];local[i].target_logits=std::move(p[j]);local[i].draft_logits=std::move(q[j]);}
        }
        streams.swap(local);rng=gen;return out;
    }catch(...){for(std::size_t i=0;i<streams.size();++i){target.rewind_sequence(streams[i].sequence_id,starts[i]);draft.rewind_sequence(streams[i].sequence_id,starts[i]);}throw;}
}
static std::vector<StreamGeneration> generate_streams_impl(LlamaModel& target,LlamaModel& draft,
    std::vector<SpeculativeStream>& streams,const std::vector<std::size_t>& budgets,
    std::size_t max_draft,const std::vector<std::int32_t>& stop_tokens,std::mt19937_64& rng,ThreadPool* pool) {
    if(&target==&draft || streams.empty() || streams.size()!=budgets.size() ||
       max_draft==std::numeric_limits<std::size_t>::max())throw std::invalid_argument("invalid stream generation arguments");
    const auto vocab=target.vocab_size();
    if(!vocab || vocab!=draft.vocab_size() || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("incompatible vocabularies");
    for(auto t:stop_tokens)if(t<0 || std::size_t(t)>=vocab)throw std::invalid_argument("invalid stop token");
    std::unordered_set<std::uint64_t> ids;std::vector<std::size_t> starts;starts.reserve(streams.size());
    for(const auto& stream:streams){
        if(!ids.insert(stream.sequence_id).second)throw std::invalid_argument("duplicate stream");
        auto a=target.sequence_position(stream.sequence_id),b=draft.sequence_position(stream.sequence_id);
        if(a!=b)throw std::invalid_argument("stream lengths differ");starts.push_back(a);
        if(stream.target_logits.size()!=vocab || stream.draft_logits.size()!=vocab)throw std::invalid_argument("invalid stream logits");
        for(float x:stream.target_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite target logits");
        for(float x:stream.draft_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite draft logits");
    }
    auto local=streams;auto gen=rng;std::vector<StreamGeneration> out(streams.size());
    try {
        for(;;){
            std::vector<bool> grouped(streams.size(),false);bool any=false;
            for(std::size_t i=0;i<local.size();++i){
                if(grouped[i] || out[i].stopped || out[i].tokens.size()==budgets[i])continue;
                any=true;const auto depth=std::min(max_draft,budgets[i]-out[i].tokens.size()-1);
                std::vector<std::size_t> indices;std::vector<SpeculativeStream> group;
                for(std::size_t j=i;j<local.size();++j){
                    if(grouped[j] || out[j].stopped || out[j].tokens.size()==budgets[j])continue;
                    if(std::min(max_draft,budgets[j]-out[j].tokens.size()-1)!=depth)continue;
                    grouped[j]=true;indices.push_back(j);group.push_back(local[j]);
                }
                auto steps=pool?speculative_stream_step_fused(target,draft,group,depth,stop_tokens,gen,*pool)
                               :speculative_stream_step(target,draft,group,depth,stop_tokens,gen);
                for(std::size_t j=0;j<indices.size();++j){const auto index=indices[j];auto& result=out[index];
                    result.tokens.insert(result.tokens.end(),steps[j].tokens.begin(),steps[j].tokens.end());
                    result.accepted+=steps[j].accepted;++result.steps;result.stopped=steps[j].stopped;
                    local[index]=std::move(group[j]);
                }
            }
            if(!any)break;
        }
        streams.swap(local);rng=gen;return out;
    } catch(...){
        for(std::size_t i=0;i<streams.size();++i){target.rewind_sequence(streams[i].sequence_id,starts[i]);draft.rewind_sequence(streams[i].sequence_id,starts[i]);}
        throw;
    }
}
std::vector<StreamGeneration> speculative_generate_streams(LlamaModel& target,LlamaModel& draft,
    std::vector<SpeculativeStream>& streams,const std::vector<std::size_t>& budgets,std::size_t max_draft,
    const std::vector<std::int32_t>& stop_tokens,std::mt19937_64& rng) {
    return generate_streams_impl(target,draft,streams,budgets,max_draft,stop_tokens,rng,nullptr);
}
std::vector<StreamGeneration> speculative_generate_streams_fused(LlamaModel& target,LlamaModel& draft,
    std::vector<SpeculativeStream>& streams,const std::vector<std::size_t>& budgets,std::size_t max_draft,
    const std::vector<std::int32_t>& stop_tokens,std::mt19937_64& rng,ThreadPool& pool) {
    return generate_streams_impl(target,draft,streams,budgets,max_draft,stop_tokens,rng,&pool);
}
SampledVerification verify_sampled_draft_batched(LlamaModel& model,const std::vector<std::int32_t>& draft,const std::vector<float>& logits,
    const std::vector<std::vector<double>>& proposals,const std::vector<double>& uniforms,double final_uniform){
    const auto vocab=model.vocab_size();if(!vocab || logits.size()!=vocab || proposals.size()!=draft.size() || uniforms.size()!=draft.size())throw std::invalid_argument("invalid sampled draft shape");
    uniform_valid(final_uniform);for(float x:logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite target logits");
    std::vector<double> totals;totals.reserve(draft.size());
    for(std::size_t i=0;i<draft.size();++i){uniform_valid(uniforms[i]);if(draft[i]<0 || std::size_t(draft[i])>=vocab)throw std::out_of_range("draft token out of range");if(proposals[i].size()!=vocab)throw std::invalid_argument("invalid proposal shape");totals.push_back(prob_total(proposals[i]));if(proposals[i][draft[i]]==0)throw std::invalid_argument("proposal token has zero probability");}
    const auto start=model.position();
    try {
        auto all=draft.empty()?std::vector<float>{}:model.prefill_all_logits(draft);
        std::size_t accepted=0;std::int32_t next=-1;
        while(accepted<draft.size()){
            const auto* x=accepted?all.data()+(accepted-1)*vocab:logits.data();
            auto decision=logits_decision(x,vocab,proposals[accepted],totals[accepted],draft[accepted],uniforms[accepted],final_uniform);
            if(!decision.accepted){next=decision.token;break;}++accepted;
        }
        const auto* x=accepted?all.data()+(accepted-1)*vocab:logits.data();std::vector<float> next_logits(x,x+vocab);
        if(accepted==draft.size()){auto p=softmax_prob(x,vocab);next=sample_weights(p,1.0,final_uniform);}
        model.rewind(start+accepted);return {accepted,next,std::move(next_logits)};
    } catch(...){model.rewind(start);throw;}
}
static SpeculativeStep depth_step_impl(LlamaModel& target,LlamaModel& draft,
    std::vector<float>& target_logits,std::vector<float>& draft_logits,std::size_t max_draft,
    const std::vector<std::int32_t>& stop_tokens,std::mt19937_64& rng,ThreadPool* pool) {
    const auto vocab=target.vocab_size();const auto start=target.position();
    if(&target==&draft || &target_logits==&draft_logits || !vocab || vocab!=draft.vocab_size() || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()) ||
       start!=draft.position() || target_logits.size()!=vocab || draft_logits.size()!=vocab || max_draft==std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("invalid depth speculation state");
    for(float x:target_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite target logits");
    for(float x:draft_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite draft logits");
    for(auto t:stop_tokens)if(t<0 || std::size_t(t)>=vocab)throw std::invalid_argument("invalid stop token");
    auto is_stop=[&](std::int32_t t){return std::find(stop_tokens.begin(),stop_tokens.end(),t)!=stop_tokens.end();};
    auto gen=rng;std::uniform_real_distribution<double> uniform(0,1);auto qlog=draft_logits;
    std::vector<std::int32_t> proposals;std::vector<std::vector<double>> probs;std::vector<PreparedProposal> prepared;std::vector<double> uniforms;
    bool deferred_last=false;
    try {
        for(std::size_t i=0;i<max_draft;++i){
            auto q=softmax_prob(qlog.data(),vocab);auto t=sample_weights(q,1,uniform(gen));
            proposals.push_back(t);if(pool)prepared.emplace_back(std::move(q));else probs.push_back(std::move(q));uniforms.push_back(uniform(gen));
            // The last proposed token is not needed to form another proposal.
            // Decode it only if the verifier accepts it; on rejection this
            // avoids a draft forward whose KV would immediately be discarded.
            const bool last=i+1==max_draft || is_stop(t);
            if(pool && last)deferred_last=true;else qlog=draft_token_with_hints(target,draft,t);
            if(is_stop(t))break;
        }
        const double final_uniform=uniform(gen);
        auto checked=pool?verify_sampled_draft_parallel(target,proposals,target_logits,prepared,uniforms,final_uniform,*pool)
                         :verify_sampled_draft_batched(target,proposals,target_logits,probs,uniforms,final_uniform);
        if(deferred_last && checked.accepted==proposals.size())qlog=draft.decode(proposals.back());
        draft.rewind(start+checked.accepted);
        SpeculativeStep out;out.accepted=checked.accepted;out.tokens.assign(proposals.begin(),proposals.begin()+checked.accepted);
        const bool accepted_stop=!out.tokens.empty() && is_stop(out.tokens.back());
        std::vector<float> plog;
        if(accepted_stop){plog=std::move(checked.next_logits);out.stopped=true;}
        else {out.tokens.push_back(checked.next_token);out.stopped=is_stop(checked.next_token);plog=target.decode(checked.next_token);qlog=draft.decode(checked.next_token);}
        target_logits.swap(plog);draft_logits.swap(qlog);rng=gen;return out;
    }catch(...){target.rewind(start);draft.rewind(start);throw;}
}
SpeculativeStep speculative_depth_step(LlamaModel& target,LlamaModel& draft,
    std::vector<float>& target_logits,std::vector<float>& draft_logits,std::size_t max_draft,
    const std::vector<std::int32_t>& stop_tokens,std::mt19937_64& rng) {
    return depth_step_impl(target,draft,target_logits,draft_logits,max_draft,stop_tokens,rng,nullptr);
}
SpeculativeStep speculative_depth_step_parallel(LlamaModel& target,LlamaModel& draft,
    std::vector<float>& target_logits,std::vector<float>& draft_logits,std::size_t max_draft,
    const std::vector<std::int32_t>& stop_tokens,std::mt19937_64& rng,ThreadPool& pool) {
    return depth_step_impl(target,draft,target_logits,draft_logits,max_draft,stop_tokens,rng,&pool);
}
ParallelGeneration speculative_generate_parallel(LlamaModel& target,LlamaModel& draft,
    std::vector<float>& target_logits,std::vector<float>& draft_logits,
    std::size_t max_tokens,std::size_t max_draft,const std::vector<std::int32_t>& stop_tokens,
    std::mt19937_64& rng,ThreadPool& pool) {
    ParallelGeneration out;if(!max_tokens)return out;
    // Reject incompatible entry state before saving a shared model twice.
    if(&target==&draft || &target_logits==&draft_logits || target.position()!=draft.position())throw std::invalid_argument("invalid parallel generation state");
    const auto start=target.position();auto old_target=target_logits,old_draft=draft_logits;auto old_rng=rng;
    try {
        while(out.tokens.size()<max_tokens){
            const auto remaining=max_tokens-out.tokens.size();
            const auto depth=std::min(max_draft,remaining-1);
            auto step=speculative_depth_step_parallel(target,draft,target_logits,draft_logits,depth,stop_tokens,rng,pool);
            out.tokens.insert(out.tokens.end(),step.tokens.begin(),step.tokens.end());
            out.accepted+=step.accepted;++out.steps;
            if(step.stopped){out.stopped=true;break;}
        }
        return out;
    }catch(...){target.rewind(start);draft.rewind(start);target_logits.swap(old_target);draft_logits.swap(old_draft);rng=old_rng;throw;}
}
GreedyVerification verify_greedy_draft_batched(LlamaModel& model,const std::vector<std::int32_t>& draft,const std::vector<float>& next_logits) {
    const auto vocab=model.vocab_size();
    if(!vocab || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()) || next_logits.size()!=vocab)
        throw std::invalid_argument("invalid target logits size");
    for(float v:next_logits)if(!std::isfinite(v))throw std::invalid_argument("non-finite target logits");
    for(auto token:draft)if(token<0 || std::size_t(token)>=vocab)throw std::out_of_range("draft token out of range");
    if(draft.empty())return {0,greedy(next_logits),next_logits};
    const auto start=model.position();
    try {
        auto logits=model.prefill_all_logits(draft);
        std::size_t accepted=0;
        while(accepted<draft.size()) {
            const float* values=accepted?logits.data()+(accepted-1)*vocab:next_logits.data();
            const auto predicted=std::int32_t(std::max_element(values,values+vocab)-values);
            if(predicted!=draft[accepted])break;
            ++accepted;
        }
        const float* values=accepted?logits.data()+(accepted-1)*vocab:next_logits.data();
        std::vector<float> next(values,values+vocab);
        auto prediction=greedy(next);
        model.rewind(start+accepted);
        return {accepted,prediction,std::move(next)};
    } catch(...) {model.rewind(start);throw;}
}
std::vector<GreedyVerification> verify_greedy_drafts_batched_depth(LlamaModel& model,const std::vector<GreedyDraft>& drafts) {
    if(drafts.empty())throw std::invalid_argument("empty draft batch");
    const auto vocab=model.vocab_size();
    if(!vocab || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()))throw std::invalid_argument("unsupported vocabulary size");
    std::unordered_set<std::uint64_t> ids;std::vector<std::size_t> starts;starts.reserve(drafts.size());
    for(const auto& d:drafts){
        if(!ids.insert(d.sequence_id).second)throw std::invalid_argument("duplicate draft sequence");
        starts.push_back(model.sequence_position(d.sequence_id));
        if(d.next_logits.size()!=vocab)throw std::invalid_argument("invalid target logits size");
        for(float x:d.next_logits)if(!std::isfinite(x))throw std::invalid_argument("non-finite target logits");
        for(auto t:d.tokens)if(t<0 || std::size_t(t)>=vocab)throw std::out_of_range("draft token out of range");
    }
    std::vector<GreedyVerification> out;out.reserve(drafts.size());
    try {
        for(std::size_t i=0;i<drafts.size();++i){const auto& d=drafts[i];
            if(d.tokens.empty()){out.push_back({0,greedy(d.next_logits),d.next_logits});continue;}
            auto logits=model.prefill_sequence_all_logits(d.sequence_id,d.tokens);
            std::size_t n=0;
            while(n<d.tokens.size()){
                const float* p=n?logits.data()+(n-1)*vocab:d.next_logits.data();
                if(std::int32_t(std::max_element(p,p+vocab)-p)!=d.tokens[n])break;
                ++n;
            }
            const float* p=n?logits.data()+(n-1)*vocab:d.next_logits.data();
            std::vector<float> next(p,p+vocab);auto id=greedy(next);
            model.rewind_sequence(d.sequence_id,starts[i]+n);
            out.push_back({n,id,std::move(next)});
        }
    } catch(...){for(std::size_t i=0;i<drafts.size();++i)model.rewind_sequence(drafts[i].sequence_id,starts[i]);throw;}
    return out;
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

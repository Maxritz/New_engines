#include "engine/parallel_speculative.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace engine::cpu {
namespace {
void valid_uniform(double x){if(!std::isfinite(x)||x<0||x>=1)throw std::invalid_argument("uniform outside [0,1)");}
void validate(std::size_t vocab,const std::vector<std::int32_t>& draft,const std::vector<PreparedProposal>& proposals,
              const std::vector<double>& uniforms,double final_uniform){
 const auto k=draft.size();if(!vocab || vocab-1>std::size_t(std::numeric_limits<std::int32_t>::max()) ||
   k>std::numeric_limits<std::size_t>::max()/vocab || proposals.size()!=k || uniforms.size()!=k)throw std::invalid_argument("invalid parallel verifier shape");
 valid_uniform(final_uniform);
 for(std::size_t i=0;i<k;++i){valid_uniform(uniforms[i]);if(draft[i]<0 || std::size_t(draft[i])>=vocab || proposals[i].size()!=vocab || proposals[i].weights()[draft[i]]==0)throw std::invalid_argument("invalid proposal");}
}
// Two-pass inverse CDF: no vocabulary-sized residual or row copy. The
// normalization and scan order match the existing FP64 decision. Recomputing
// exponentials trades extra CPU work for bounded temporary memory.
std::int32_t sample_residual(const float* row,std::size_t n,float max,double sum,const PreparedProposal& q,double uniform){
 double mass=0;for(std::size_t i=0;i<n;++i)mass+=std::max(0.,std::exp(double(row[i])-double(max))/sum-q.weights()[i]/q.total());
 if(!(mass>0) || !std::isfinite(mass))throw std::runtime_error("empty residual distribution");
 const double threshold=uniform*mass;double cumulative=0;std::int32_t last=-1;
 for(std::size_t i=0;i<n;++i){const double w=std::max(0.,std::exp(double(row[i])-double(max))/sum-q.weights()[i]/q.total());if(w>0){last=std::int32_t(i);cumulative+=w;if(threshold<cumulative)return last;}}
 if(last<0)throw std::runtime_error("empty residual distribution");return last;
}
std::int32_t sample_bonus(const float* logits,std::size_t n,double uniform){
 const float max=finite_max_logits(logits,n);std::vector<double> p(n);double sum=0;
 for(std::size_t i=0;i<n;++i){p[i]=std::exp(double(logits[i])-double(max));sum+=p[i];}
 for(auto& x:p)x/=sum;double c=0;std::int32_t last=-1;
 for(std::size_t i=0;i<n;++i)if(p[i]>0){last=std::int32_t(i);c+=p[i];if(uniform<c)return last;}
 if(last<0)throw std::runtime_error("empty target distribution");return last;
}
}
ParallelSampledDecision parallel_sampled_decisions(const std::vector<float>& prefix,const std::vector<float>& all,
    const std::vector<std::int32_t>& draft,const std::vector<PreparedProposal>& proposals,
    const std::vector<double>& uniforms,double final_uniform,ThreadPool& pool){
 const auto vocab=prefix.size(),k=draft.size();
 validate(vocab,draft,proposals,uniforms,final_uniform);
 if(all.size()!=k*vocab)throw std::invalid_argument("invalid parallel verifier logits shape");
 // 0 = rejected, 1 = accepted, 2 = invalid target row. Workers own
 // separate byte elements; the submitter reads them only after pool.run.
 std::vector<unsigned char> status(k,0);std::vector<float> maxima(k);std::vector<double> sums(k);
 // Publish the earliest rejected or invalid row. Later rows cannot change the
 // serial decision; lower-index rows must still finish to determine the first.
 std::atomic<std::size_t> stop{k};
 auto publish_stop=[&](std::size_t i){auto current=stop.load(std::memory_order_relaxed);
  while(i<current && !stop.compare_exchange_weak(current,i,std::memory_order_relaxed)){};};
 if(k)pool.run(k,[&](std::size_t begin,std::size_t end){for(std::size_t i=begin;i<end;++i){
  if(i>=stop.load(std::memory_order_relaxed))break;
  const float* row=i?all.data()+(i-1)*vocab:prefix.data();float maximum;
  try { maximum=finite_max_logits(row,vocab); }
  catch(const std::invalid_argument&) {status[i]=2;publish_stop(i);break;}
  double sum=0;for(std::size_t j=0;j<vocab;++j)sum+=std::exp(double(row[j])-double(maximum));
  const auto token=draft[i];const double proposed=std::exp(double(row[token])-double(maximum));maxima[i]=maximum;sums[i]=sum;
  status[i]=uniforms[i]*(proposals[i].weights()[token]/proposals[i].total())*sum<proposed?1:0;
  if(!status[i]){publish_stop(i);break;}
 }});
 // Examine invalid rows and rejections in draft order; invalid unused suffix
 // rows must not mask a preceding rejection. Vocab and pointers were already
 // validated, so finite_max_logits can only reject non-finite values here.
 std::size_t first=0;
 while(first<k) {
  if(status[first]==2)throw std::invalid_argument("non-finite logits");
  if(status[first]==0)break;
  ++first;
 }
 if(first<k){const float* row=first?all.data()+(first-1)*vocab:prefix.data();
  return {first,sample_residual(row,vocab,maxima[first],sums[first],proposals[first],final_uniform)};
 }
 const float* row=k?all.data()+(k-1)*vocab:prefix.data();return {k,sample_bonus(row,vocab,final_uniform)};
}
SampledVerification verify_sampled_draft_parallel(LlamaModel& model,const std::vector<std::int32_t>& draft,
    const std::vector<float>& prefix,const std::vector<PreparedProposal>& proposals,const std::vector<double>& uniforms,
    double final_uniform,ThreadPool& pool){
 const auto vocab=model.vocab_size();if(prefix.size()!=vocab)throw std::invalid_argument("invalid verifier shape");
 validate(vocab,draft,proposals,uniforms,final_uniform);(void)finite_max_logits(prefix.data(),vocab);
 const auto start=model.position();try{
  auto all=draft.empty()?std::vector<float>{}:model.prefill_all_logits(draft);
  auto result=parallel_sampled_decisions(prefix,all,draft,proposals,uniforms,final_uniform,pool);
  const auto* row=result.accepted?all.data()+(result.accepted-1)*vocab:prefix.data();std::vector<float> logits(row,row+vocab);
  model.rewind(start+result.accepted);return {result.accepted,result.next_token,std::move(logits)};
 }catch(...){model.rewind(start);throw;}
}
}

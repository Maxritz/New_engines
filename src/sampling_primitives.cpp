#include "engine/sampling_primitives.h"
#include "engine/cpu.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#if !defined(ENGINE_DISABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_SAMPLER_X86 1
#endif
namespace engine::cpu {
namespace {
void valid_state(const SoftmaxState& x){
    if(!x.count){if(x.sum!=0 || x.maximum!=-std::numeric_limits<double>::infinity())throw std::invalid_argument("invalid empty softmax state");}
    else if(!std::isfinite(x.maximum) || !std::isfinite(x.sum) || !(x.sum>0))throw std::invalid_argument("invalid softmax state");
}
#ifdef ENGINE_SAMPLER_X86
__attribute__((target("avx2")))
float avx2_finite_max(const float* logits,std::size_t n){
    __m256 largest=_mm256_set1_ps(-std::numeric_limits<float>::infinity());
    const __m256 signmask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 finite_max=_mm256_set1_ps(std::numeric_limits<float>::max());std::size_t i=0;
    for(;n-i>=8;i+=8){auto x=_mm256_loadu_ps(logits+i);auto finite=_mm256_cmp_ps(_mm256_and_ps(x,signmask),finite_max,_CMP_LE_OQ);if(_mm256_movemask_ps(finite)!=255)throw std::invalid_argument("non-finite logits");largest=_mm256_max_ps(largest,x);}
    alignas(32) float lane[8];_mm256_store_ps(lane,largest);double maximum=-std::numeric_limits<double>::infinity();for(float x:lane)maximum=std::max(maximum,double(x));
    for(;i<n;++i){if(!std::isfinite(logits[i]))throw std::invalid_argument("non-finite logits");maximum=std::max(maximum,double(logits[i]));}
    return float(maximum);
}
__attribute__((target("avx2")))
SoftmaxState avx2_chunk(const float* logits,std::size_t n){
    const double maximum=avx2_finite_max(logits,n);double sum=0;
    for(std::size_t i=0;i<n;++i)sum+=std::exp(double(logits[i])-maximum);return {maximum,sum,n};
}
#endif
std::uint64_t bits64(std::uint32_t high,std::uint32_t low){return (std::uint64_t(high)<<32)|low;}
double random_open(std::uint64_t seed,std::uint64_t stream,std::uint64_t index){
    const auto v=philox4x32_10({std::uint32_t(index),std::uint32_t(std::uint64_t(index)>>32),std::uint32_t(stream),std::uint32_t(stream>>32)}, {std::uint32_t(seed),std::uint32_t(seed>>32)});
    // 52 bits plus a midpoint; unlike 53-bit midpoint conversion this cannot
    // round to 1.0 in binary64, including the largest representable integer.
    return (double(bits64(v[0],v[1])>>12)+0.5)*0x1p-52;
}
template<class Weight> std::int32_t gumbel_argmax(std::size_t n,Weight weight,std::uint64_t seed,std::uint64_t stream){
    double best=-std::numeric_limits<double>::infinity();std::int32_t chosen=-1;
    for(std::size_t i=0;i<n;++i){const double w=weight(i);if(!(w>0))continue;
        const double u=random_open(seed,stream,i);const double score=std::log(w)-std::log(-std::log(u));
        if(score>best){best=score;chosen=std::int32_t(i);}
    }
    if(chosen<0)throw std::runtime_error("empty residual distribution");return chosen;
}
}
float finite_max_logits(const float* logits,std::size_t count){
    if(!count || !logits)throw std::invalid_argument("invalid logit span");
#ifdef ENGINE_SAMPLER_X86
    if(count>=32 && cpu_features().avx2)return avx2_finite_max(logits,count);
#endif
    float maximum=-std::numeric_limits<float>::infinity();
    for(std::size_t i=0;i<count;++i){if(!std::isfinite(logits[i]))throw std::invalid_argument("non-finite logits");maximum=std::max(maximum,logits[i]);}
    return maximum;
}
SoftmaxState softmax_chunk(const float* logits,std::size_t count){
    SoftmaxState state{-std::numeric_limits<double>::infinity(),0,0};
    if(count && !logits)throw std::invalid_argument("null logits");
    for(std::size_t i=0;i<count;++i){if(!std::isfinite(logits[i]))throw std::invalid_argument("non-finite logits");state.maximum=std::max(state.maximum,double(logits[i]));}
    for(std::size_t i=0;i<count;++i)state.sum+=std::exp(double(logits[i])-state.maximum);
    state.count=count;return state;
}
SoftmaxState merge_softmax(SoftmaxState a,SoftmaxState b){
    valid_state(a);valid_state(b);if(!a.count)return b;if(!b.count)return a;
    if(b.count>std::numeric_limits<std::size_t>::max()-a.count)throw std::overflow_error("softmax count overflow");
    const auto maximum=std::max(a.maximum,b.maximum);
    const double sum=a.sum*std::exp(a.maximum-maximum)+b.sum*std::exp(b.maximum-maximum);
    if(!std::isfinite(sum))throw std::overflow_error("softmax sum overflow");
    return {maximum,sum,a.count+b.count};
}
SoftmaxState online_softmax(const std::vector<float>& logits,std::size_t chunk_size){
    if(!chunk_size || logits.empty())throw std::invalid_argument("invalid softmax size");
    SoftmaxState out{-std::numeric_limits<double>::infinity(),0,0};
    for(std::size_t i=0;i<logits.size();){auto n=std::min(chunk_size,logits.size()-i);out=merge_softmax(out,softmax_chunk(logits.data()+i,n));i+=n;}
    return out;
}
SoftmaxState online_softmax_avx2(const std::vector<float>& logits,std::size_t chunk_size){
    if(!chunk_size || logits.empty())throw std::invalid_argument("invalid softmax size");
#ifdef ENGINE_SAMPLER_X86
    if(cpu_features().avx2){SoftmaxState out{-std::numeric_limits<double>::infinity(),0,0};
        for(std::size_t i=0;i<logits.size();){auto n=std::min(chunk_size,logits.size()-i);out=merge_softmax(out,avx2_chunk(logits.data()+i,n));i+=n;}return out;}
#endif
    return online_softmax(logits,chunk_size);
}
PreparedProposal::PreparedProposal(std::vector<double> weights):weights_(std::move(weights)),total_(0){
    if(weights_.empty() || weights_.size()-1>std::size_t(std::numeric_limits<std::int32_t>::max()))throw std::invalid_argument("invalid probability size");
    for(double q:weights_){if(!std::isfinite(q)||q<0)throw std::invalid_argument("invalid proposal probability");total_+=q;}
    if(!std::isfinite(total_) || std::abs(total_-1)>1e-9)throw std::invalid_argument("proposal probabilities must sum to one");
}
std::array<std::uint32_t,4> philox4x32_10(std::array<std::uint32_t,4> c,std::array<std::uint32_t,2> k){
    constexpr std::uint32_t m0=0xD2511F53u,m1=0xCD9E8D57u,w0=0x9E3779B9u,w1=0xBB67AE85u;
    for(int r=0;r<10;++r){const std::uint64_t a=std::uint64_t(m0)*c[0],b=std::uint64_t(m1)*c[2];
        c={std::uint32_t(b>>32)^c[1]^k[0],std::uint32_t(b),std::uint32_t(a>>32)^c[3]^k[1],std::uint32_t(a)};k[0]+=w0;k[1]+=w1;}
    return c;
}
double philox_uniform_open(std::uint64_t seed,std::uint64_t stream_id,std::uint64_t index){return random_open(seed,stream_id,index);}
std::int32_t residual_gumbel(const std::vector<double>& p,const PreparedProposal& proposal,std::uint64_t seed,std::uint64_t stream){
    if(p.size()!=proposal.size())throw std::invalid_argument("invalid target shape");double ps=0;
    for(double x:p){if(!std::isfinite(x)||x<0)throw std::invalid_argument("invalid target probability");ps+=x;}
    if(!std::isfinite(ps)||std::abs(ps-1)>1e-9)throw std::invalid_argument("target probabilities must sum to one");
    return gumbel_argmax(p.size(),[&](std::size_t i){return std::max(0.,p[i]/ps-proposal.weights()[i]/proposal.total());},seed,stream);
}
SpeculativeDecision gumbel_logits_decision(const std::vector<float>& logits,const PreparedProposal& q,std::int32_t token,double u,
        std::uint64_t seed,std::uint64_t stream,std::size_t chunk_size){
    if(logits.size()!=q.size() || token<0 || std::size_t(token)>=q.size() || q.weights()[token]==0 || !std::isfinite(u)||u<0||u>=1)
        throw std::invalid_argument("invalid proposal or uniform");
    const auto s=online_softmax_avx2(logits,chunk_size);const auto proposed=std::exp(double(logits[token])-s.maximum);
    // Equivalent to u < p(token)/q(token), with q normalized by its cached sum.
    if(u*q.weights()[token]*s.sum<proposed*q.total())return {true,token};
    const auto replacement=gumbel_argmax(logits.size(),[&](std::size_t i){return std::max(0.,std::exp(double(logits[i])-s.maximum)/s.sum-q.weights()[i]/q.total());},seed,stream);
    return {false,replacement};
}
}

#include "engine/experimental_speculative.h"
#include "engine/cpu.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#if !defined(ENGINE_DISABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_EXPERIMENTAL_AVX2 1
#endif
namespace engine::cpu {
namespace {
// The supplied Zen3 sampler uses this degree-9 approximation of 2^f, f in
// [0,1). It is deliberately isolated from the exact production sampler.
#ifdef ENGINE_EXPERIMENTAL_AVX2
__attribute__((target("avx2,fma"),always_inline))
static inline void approx_exp8(const float* in,float maximum,float* out) {
    auto x=_mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(in),_mm256_set1_ps(maximum)),_mm256_set1_ps(-87.f));
    auto y=_mm256_mul_ps(x,_mm256_set1_ps(1.4426950408889634f));auto nf=_mm256_floor_ps(y);auto f=_mm256_sub_ps(y,nf);
    auto p=_mm256_set1_ps(1.0178086009239696e-07f);
    p=_mm256_fmadd_ps(p,f,_mm256_set1_ps(1.3215486790144305e-06f));
    p=_mm256_fmadd_ps(p,f,_mm256_set1_ps(1.5252733804059838e-05f));
    p=_mm256_fmadd_ps(p,f,_mm256_set1_ps(0.00015403530393381606f));
    p=_mm256_fmadd_ps(p,f,_mm256_set1_ps(0.0013333558146428441f));
    p=_mm256_fmadd_ps(p,f,_mm256_set1_ps(0.0096181291076284769f));
    p=_mm256_fmadd_ps(p,f,_mm256_set1_ps(0.055504108664821576f));
    p=_mm256_fmadd_ps(p,f,_mm256_set1_ps(0.24022650695910069f));
    p=_mm256_fmadd_ps(p,f,_mm256_set1_ps(0.69314718055994529f));
    p=_mm256_fmadd_ps(p,f,_mm256_set1_ps(1.f));
    auto ni=_mm256_cvtps_epi32(nf);auto ei=_mm256_slli_epi32(_mm256_add_epi32(ni,_mm256_set1_epi32(127)),23);
    _mm256_storeu_ps(out,_mm256_mul_ps(p,_mm256_castsi256_ps(ei)));
}
// Keep the vector loop inside the ISA-specific function so the range-reduced
// exponential is inlined rather than crossing the dispatch boundary per 8 lanes.
__attribute__((target("avx2,fma")))
static std::size_t residual_avx2(const float* logits,const double* q,double* weights,
        std::size_t n,float maximum,double sum,double qs,double& mass){
    std::size_t i=0;float values[8];
    for(;n-i>=8;i+=8){approx_exp8(logits+i,maximum,values);for(std::size_t j=0;j<8;++j){auto w=std::max(0.0,double(values[j])/sum-q[i+j]/qs);weights[i+j]=w;mass+=w;}}
    return i;
}
#endif
std::int32_t sample(const std::vector<double>& w,double mass,double u) {
    if(!(mass>0) || !std::isfinite(mass))throw std::runtime_error("empty residual distribution");
    const double threshold=u*mass;double cumulative=0;std::int32_t last=-1;
    for(std::size_t i=0;i<w.size();++i)if(w[i]>0){last=static_cast<std::int32_t>(i);cumulative+=w[i];if(cumulative>threshold)return last;}
    if(last<0)throw std::runtime_error("empty residual distribution");return last;
}
}
ExperimentalSpeculativeDecision experimental_speculative_logits_decision(const std::vector<float>& logits,const std::vector<double>& q,
    std::int32_t token,double accept_u,double replacement_u) {
    const auto n=logits.size();if(!n || n!=q.size() || n-1>std::size_t(std::numeric_limits<std::int32_t>::max()) || token<0 || std::size_t(token)>=n)
        throw std::invalid_argument("invalid proposal token or shape");
    if(!std::isfinite(accept_u)||accept_u<0||accept_u>=1 || !std::isfinite(replacement_u)||replacement_u<0||replacement_u>=1)
        throw std::invalid_argument("invalid uniform");
    float maximum=-std::numeric_limits<float>::infinity();double qs=0;
    for(std::size_t i=0;i<n;++i){if(!std::isfinite(logits[i]) || !std::isfinite(q[i]) || q[i]<0)throw std::invalid_argument("invalid logits or probability");maximum=std::max(maximum,logits[i]);qs+=q[i];}
    if(!std::isfinite(qs) || std::abs(qs-1)>1e-9 || q[token]==0)throw std::invalid_argument("invalid proposal distribution");
    double sum=0;for(float x:logits)sum+=std::exp(double(x)-double(maximum));
    const double proposed=std::exp(double(logits[token])-double(maximum));
    if(accept_u*(q[token]/qs)*sum<proposed)return {{true,token},false,0};
    std::vector<double> weights(n);double mass=0;std::size_t i=0;bool approximate=false;
#ifdef ENGINE_EXPERIMENTAL_AVX2
    if(n>=8 && cpu_features().avx2 && cpu_features().fma){
        approximate=true;i=residual_avx2(logits.data(),q.data(),weights.data(),n,maximum,sum,qs,mass);
    }
#endif
    for(;i<n;++i){auto w=std::max(0.0,std::exp(double(logits[i])-double(maximum))/sum-q[i]/qs);weights[i]=w;mass+=w;}
    // Approximation can invent tiny residual mass or erase it; always retry
    // scalar for near-zero residual, including a computed zero.
    if(approximate && mass<=1e-3){approximate=false;mass=0;for(std::size_t j=0;j<n;++j){auto w=std::max(0.0,std::exp(double(logits[j])-double(maximum))/sum-q[j]/qs);weights[j]=w;mass+=w;}}
    return {{false,sample(weights,mass,replacement_u)},approximate,mass};
}
}

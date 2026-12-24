#include "engine/ops.h"
#include "engine/cpu.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#if !defined(ENGINE_DISABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_OPS_X86 1
#endif

namespace engine::cpu {
bool prism_hadamard(float* values,std::size_t width,std::size_t block,const std::int32_t* signs,bool inverse) {
    if(!values || !width || !block || (block&(block-1)) || width%block)return false;
    if(signs)for(std::size_t i=0;i<width;++i)if(signs[i]!=1 && signs[i]!=-1)return false;
    if(!inverse && signs)for(std::size_t i=0;i<width;++i)values[i]*=float(signs[i]);
    const float scale=1.f/std::sqrt(float(block));
    for(std::size_t start=0;start<width;start+=block) {
        for(std::size_t half=1;half<block;half*=2)for(std::size_t group=0;group<block;group+=2*half)
            for(std::size_t j=0;j<half;++j){const auto a=values[start+group+j],b=values[start+group+j+half];values[start+group+j]=a+b;values[start+group+j+half]=a-b;}
        for(std::size_t j=0;j<block;++j)values[start+j]*=scale;
    }
    if(inverse && signs)for(std::size_t i=0;i<width;++i)values[i]*=float(signs[i]);
    return true;
}
bool rms_norm(const float* x, const float* weight, float* out, std::size_t n, float epsilon) {
    if (!n || !(epsilon > 0) || !std::isfinite(epsilon)) return false;
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i) sum += double(x[i]) * x[i];
    const float scale = float(1.0 / std::sqrt(sum / double(n) + epsilon));
    for (std::size_t i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
    return true;
}
bool rms_norm_ggml(const float* x,const float* weight,float* out,std::size_t n,float epsilon) {
    if(!x||!weight||!out||!n||!(epsilon>0)||!std::isfinite(epsilon))return false;
    double sum=0;for(std::size_t i=0;i<n;++i){float square=x[i]*x[i];sum+=square;}
    const float mean=float(sum/double(n)),scale=1.f/std::sqrt(mean+epsilon);
    for(std::size_t i=0;i<n;++i)out[i]=x[i]*scale*weight[i];return true;
}
bool rope_interleaved(float* x, std::size_t n, std::size_t position, float base) {
    if (!n || n % 2 || !(base > 0) || !std::isfinite(base)) return false;
    for (std::size_t i = 0; i < n; i += 2) {
        double theta = double(position) * std::pow(double(base), -double(i) / double(n));
        float c = float(std::cos(theta)), s = float(std::sin(theta));
        float a = x[i], b = x[i+1];
        x[i] = a*c - b*s; x[i+1] = a*s + b*c;
    }
    return true;
}
bool rope_qwen35_text(float* x,std::size_t width,std::size_t n,std::size_t position,float base,float freq_scale) {
    if(!x||!n||n%2||n>width||!(base>0)||!std::isfinite(base)||!(freq_scale>0)||!std::isfinite(freq_scale))return false;
    // ggml advances theta in float, rather than evaluating each power anew.
    float theta=float(position),step=std::pow(base,-2.f/float(n));
    for(std::size_t i=0;i<n/2;++i){float t=theta*freq_scale,c=std::cos(t),s=std::sin(t),a=x[i],b=x[i+n/2];x[i]=a*c-b*s;x[i+n/2]=a*s+b*c;theta*=step;}
    return true;
}
void silu_multiply(const float* gate, const float* up, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        // Equivalent stable sigmoid branches avoid exponential overflow.
        const float sigmoid = g >= 0 ? 1.f / (1.f + std::exp(-g)) : std::exp(g) / (1.f + std::exp(g));
        out[i] = g * sigmoid * up[i];
    }
}
#ifdef ENGINE_OPS_X86
__attribute__((target("avx2")))
static double dot_attention_avx(const float* q,const float* k,std::size_t width) {
    __m256d acc=_mm256_setzero_pd();std::size_t i=0;
    for(;i+4<=width;i+=4){const auto a=_mm256_cvtps_pd(_mm_loadu_ps(q+i));const auto b=_mm256_cvtps_pd(_mm_loadu_ps(k+i));acc=_mm256_add_pd(acc,_mm256_mul_pd(a,b));}
    alignas(32) double tmp[4];_mm256_store_pd(tmp,acc);double sum=(tmp[0]+tmp[1])+(tmp[2]+tmp[3]);
    for(;i<width;++i)sum+=double(q[i])*k[i];
    return sum;
}
#endif
bool attention_strided(const float* query,const float* keys,const float* values,
                       float* out,double* scores,std::size_t length,std::size_t width,std::size_t stride) {
    if(!query || !keys || !values || !out || !scores || !length || !width || stride<width ||
       length>std::numeric_limits<std::size_t>::max()-width ||
       (length-1)>(std::numeric_limits<std::size_t>::max()-width)/stride) return false;
    const double scale=1.0/std::sqrt(double(width));
    double maximum=-std::numeric_limits<double>::infinity();
    for(std::size_t t=0;t<length;++t) {
        double sum=0; const auto* key=keys+t*stride;
#ifdef ENGINE_OPS_X86
        static const bool avx=cpu_features().avx2;
        if(avx && width>=16)sum=dot_attention_avx(query,key,width);
        else
#endif
        for(std::size_t i=0;i<width;++i) sum+=double(query[i])*key[i];
        scores[t]=sum*scale; if(!std::isfinite(scores[t])) return false;
        maximum=std::max(maximum,scores[t]);
    }
    double denom=0;
    for(std::size_t t=0;t<length;++t) {scores[t]=std::exp(scores[t]-maximum);denom+=scores[t];}
    auto* sums=scores+length; std::fill_n(sums,width,0.0);
    for(std::size_t t=0;t<length;++t) {
        const auto* row=values+t*stride; const double weight=scores[t];
        for(std::size_t i=0;i<width;++i) sums[i]+=weight*row[i];
    }
    for(std::size_t i=0;i<width;++i) out[i]=float(sums[i]/denom);
    return true;
}
bool attention(const float* query,const float* keys,const float* values,
               float* out,std::size_t length,std::size_t width) {
    if(!length || !width || length>std::numeric_limits<std::size_t>::max()/width) return false;
    if(length>std::numeric_limits<std::size_t>::max()-width) return false;
    std::vector<double> scores(length+width);
    return attention_strided(query,keys,values,out,scores.data(),length,width,width);
}
bool attention_split_history(const float* query,const float* keys,const float* values,
                             float* out,std::size_t length,std::size_t width,
                             std::size_t stride,ThreadPool& pool) {
    const auto max=std::numeric_limits<std::size_t>::max();
    if(!query||!keys||!values||!out||!length||!width||stride<width ||
       (length-1)>(max-width)/stride || width>max-2)return false;
    const auto parts=std::min(length,pool.size());
    if(parts>max/(width+2))return false;
    std::vector<double> partial(parts*(width+2),0.0);
    std::vector<unsigned char> failed(parts,0);
    const double scale=1.0/std::sqrt(double(width));
    pool.run(parts,[&](std::size_t begin,std::size_t end){
        for(auto p=begin;p<end;++p){
            const auto base=length/parts,extra=length%parts;
            const auto start=p*base+std::min(p,extra),stop=start+base+(p<extra);
            auto* accum=partial.data()+p*(width+2);double maximum=-std::numeric_limits<double>::infinity(),denom=0;
            for(auto t=start;t<stop;++t){double dot=0;const auto* k=keys+t*stride;
#ifdef ENGINE_OPS_X86
                static const bool avx=cpu_features().avx2;
                if(avx && width>=16)dot=dot_attention_avx(query,k,width);else
#endif
                for(std::size_t i=0;i<width;++i)dot+=double(query[i])*k[i];
                const double score=dot*scale;if(!std::isfinite(score)){failed[p]=1;break;}
                const auto new_max=std::max(maximum,score);
                const auto previous=std::isinf(maximum)?0.0:std::exp(maximum-new_max);
                const auto weight=std::exp(score-new_max);denom=denom*previous+weight;
                const auto* v=values+t*stride;for(std::size_t i=0;i<width;++i)accum[i]=accum[i]*previous+weight*v[i];
                maximum=new_max;
            }
            accum[width]=maximum;accum[width+1]=denom;
        }
    });
    if(std::any_of(failed.begin(),failed.end(),[](unsigned char f){return f!=0;}))return false;
    double maximum=-std::numeric_limits<double>::infinity();for(std::size_t p=0;p<parts;++p)maximum=std::max(maximum,partial[p*(width+2)+width]);
    std::vector<double> result(width,0.0);double denom=0;
    for(std::size_t p=0;p<parts;++p){const auto* a=partial.data()+p*(width+2);const double factor=std::exp(a[width]-maximum);denom+=factor*a[width+1];for(std::size_t i=0;i<width;++i)result[i]+=factor*a[i];}
    for(std::size_t i=0;i<width;++i)out[i]=float(result[i]/denom);return true;
}
bool attention_windowed(const float* query,const float* keys,const float* values,
                        float* out,double* scores,std::size_t total,
                        std::size_t sinks,std::size_t window,
                        std::size_t width,std::size_t stride,
                        bool v_prune,double v_margin) {
    if(!query || !keys || !values || !out || !scores || !total || !width || stride < width ||
       window < 1 ||
       total > std::numeric_limits<std::size_t>::max() - width ||
       (total - 1) > (std::numeric_limits<std::size_t>::max() - width) / stride) return false;
    if(!std::isfinite(v_margin)) return false;
    const bool prune = v_prune && v_margin > 0.0;
    const double scale = 1.0 / std::sqrt(double(width));
    const auto sink_hi = std::min(sinks, total);
    const auto roll_lo = (total > window) ? total - window : (std::size_t)0;
    double maximum = -std::numeric_limits<double>::infinity();
    for(auto t = std::size_t(0); t < sink_hi; ++t) {
        double sum = 0; const auto* key = keys + t * stride;
#ifdef ENGINE_OPS_X86
        static const bool avx = cpu_features().avx2;
        if(avx && width >= 16) sum = dot_attention_avx(query, key, width); else
#endif
        for(std::size_t i = 0; i < width; ++i) sum += double(query[i]) * key[i];
        const double score = sum * scale;
        if(!std::isfinite(score)) return false;
        scores[t] = score; maximum = std::max(maximum, score);
    }
    for(auto t = std::max(sinks, roll_lo); t < total; ++t) {
        double sum = 0; const auto* key = keys + t * stride;
#ifdef ENGINE_OPS_X86
        static const bool avx = cpu_features().avx2;
        if(avx && width >= 16) sum = dot_attention_avx(query, key, width); else
#endif
        for(std::size_t i = 0; i < width; ++i) sum += double(query[i]) * key[i];
        const double score = sum * scale;
        if(!std::isfinite(score)) return false;
        scores[t] = score; maximum = std::max(maximum, score);
    }
    double denom = 0.0;
    for(auto t = std::size_t(0); t < sink_hi; ++t) {
        // Sinks are pinned (never pruned): they are the load-bearing tokens.
        const double w = std::exp(scores[t] - maximum);
        scores[t] = w; denom += w;
    }
    for(auto t = std::max(sinks, roll_lo); t < total; ++t) {
        const double w = prune && scores[t] < maximum - v_margin ? 0.0 : std::exp(scores[t] - maximum);
        scores[t] = w; denom += w;
    }
    if(denom <= 0.0) return false;
    auto* sums = scores + total; std::fill_n(sums, width, 0.0);
    for(auto t = std::size_t(0); t < sink_hi; ++t) {
        const double w = scores[t];
        if(w == 0.0) continue;  // pruned token: skip its V reads entirely
        const auto* row = values + t * stride;
        for(std::size_t i = 0; i < width; ++i) sums[i] += w * row[i];
    }
    for(auto t = std::max(sinks, roll_lo); t < total; ++t) {
        const double w = scores[t];
        if(w == 0.0) continue;
        const auto* row = values + t * stride;
        for(std::size_t i = 0; i < width; ++i) sums[i] += w * row[i];
    }
    for(std::size_t i = 0; i < width; ++i) out[i] = float(sums[i] / denom);
    return true;
}

bool attention_windowed_causal(const float* q,const float* keys,const float* values,float* out,
                               double* scratch,std::size_t queries,std::size_t prefix,
                               std::size_t sinks,std::size_t window,
                               std::size_t width,std::size_t q_stride,std::size_t kv_stride) {
    constexpr std::size_t qb = 4, kb = 32;
    const auto max = std::numeric_limits<std::size_t>::max();
    if(!q || !keys || !values || !out || !scratch || !queries || !width || q_stride < width || kv_stride < width ||
       window < 1 ||
       queries > max - prefix || width > (max - 40) / 4 ||
       (queries - 1) > (max - width) / q_stride || (prefix + queries - 1) > (max - width) / kv_stride) return false;
    auto* accum = scratch; auto* maxima = accum + qb * width; auto* totals = maxima + qb; auto* scores = totals + qb;
    const double scale = 1.0 / std::sqrt(double(width));
    for(std::size_t start = 0; start < queries; start += std::min(qb, queries - start)) {
        const auto count = std::min(qb, queries - start);
        std::fill_n(accum, count * width, 0.0); std::fill_n(maxima, count, -std::numeric_limits<double>::infinity()); std::fill_n(totals, count, 0.0);
        const auto max_keys = prefix + start + count;
        // Lowest rolling-window floor across the query block (first query).
        // Sink blocks [0, sinks) are always included.
        const auto block_floor = std::max<std::size_t>(sinks, prefix + start + 1 > window ? prefix + start + 1 - window : 0);
        for(std::size_t k0 = 0; k0 < max_keys; k0 += std::min(kb, max_keys - k0)) {
            const auto kend = k0 + std::min(kb, max_keys - k0);
            if(k0 >= sinks && kend <= block_floor) continue;
            for(std::size_t j = 0; j < count; ++j) {
                const auto pos = prefix + start + j;
                const auto sink_hi = std::min(sinks, pos + 1);
                const auto roll_lo = pos + 1 > window ? pos + 1 - window : (std::size_t)0;
                const auto roll_start = std::max(sinks, roll_lo);
                const auto visible_upper = std::min(kend, pos + 1);
                double block_max = -std::numeric_limits<double>::infinity();
                for(std::size_t k = k0; k < std::min(kend, sink_hi); ++k) {
                    // Sink part: absolute positions [0, sink_hi).
                    double dot = 0; const auto* key = keys + k * kv_stride;
#ifdef ENGINE_OPS_X86
                    static const bool avx = cpu_features().avx2;
                    if(avx && width >= 16) dot = dot_attention_avx(q + (start + j) * q_stride, key, width); else
#endif
                    for(std::size_t d = 0; d < width; ++d) dot += double(q[(start + j) * q_stride + d]) * key[d];
                    const double score = dot * scale; if(!std::isfinite(score)) return false;
                    scores[k - k0] = score; block_max = std::max(block_max, score);
                }
                for(std::size_t k = std::max(k0, roll_start); k < visible_upper; ++k) {
                    // Rolling part: absolute positions [roll_start, pos].
                    double dot = 0; const auto* key = keys + k * kv_stride;
#ifdef ENGINE_OPS_X86
                    static const bool avx = cpu_features().avx2;
                    if(avx && width >= 16) dot = dot_attention_avx(q + (start + j) * q_stride, key, width); else
#endif
                    for(std::size_t d = 0; d < width; ++d) dot += double(q[(start + j) * q_stride + d]) * key[d];
                    const double score = dot * scale; if(!std::isfinite(score)) return false;
                    scores[k - k0] = score; block_max = std::max(block_max, score);
                }
                const double new_max = std::max(maxima[j], block_max);
                const double old_scale = std::isinf(maxima[j]) ? 0.0 : std::exp(maxima[j] - new_max);
                totals[j] *= old_scale; auto* dst = accum + j * width;
                for(std::size_t d = 0; d < width; ++d) dst[d] *= old_scale;
                for(std::size_t k = k0; k < std::min(kend, sink_hi); ++k) {
                    const double weight = std::exp(scores[k - k0] - new_max);
                    totals[j] += weight;
                    const auto* v = values + k * kv_stride;
                    for(std::size_t d = 0; d < width; ++d) dst[d] += weight * v[d];
                }
                for(std::size_t k = std::max(k0, roll_start); k < visible_upper; ++k) {
                    const double weight = std::exp(scores[k - k0] - new_max);
                    totals[j] += weight;
                    const auto* v = values + k * kv_stride;
                    for(std::size_t d = 0; d < width; ++d) dst[d] += weight * v[d];
                }
                maxima[j] = new_max;
            }
        }
        for(std::size_t j = 0; j < count; ++j) for(std::size_t d = 0; d < width; ++d)
            out[(start + j) * q_stride + d] = float(accum[j * width + d] / totals[j]);
    }
    return true;
}

bool attention_tiled_causal(const float* q,const float* keys,const float* values,float* out,
                            double* scratch,std::size_t queries,std::size_t prefix,
                            std::size_t width,std::size_t q_stride,std::size_t kv_stride) {
    constexpr std::size_t qb=4,kb=32;
    const auto max=std::numeric_limits<std::size_t>::max();
    if(!q||!keys||!values||!out||!scratch||!queries||!width||q_stride<width||kv_stride<width ||
       queries>max-prefix || width>(max-40)/4 ||
       (queries-1)>(max-width)/q_stride || (prefix+queries-1)>(max-width)/kv_stride) return false;
    auto* accum=scratch; auto* maxima=accum+qb*width; auto* totals=maxima+qb; auto* scores=totals+qb;
    const double scale=1.0/std::sqrt(double(width));
    for(std::size_t start=0;start<queries;start+=std::min(qb,queries-start)) {
        const auto count=std::min(qb,queries-start);
        std::fill_n(accum,count*width,0.0); std::fill_n(maxima,count,-std::numeric_limits<double>::infinity()); std::fill_n(totals,count,0.0);
        const auto max_keys=prefix+start+count;
        for(std::size_t k0=0;k0<max_keys;k0+=std::min(kb,max_keys-k0)) {
            const auto kend=k0+std::min(kb,max_keys-k0);
            for(std::size_t j=0;j<count;++j) {
                const auto visible=std::min(kend,prefix+start+j+1); if(k0>=visible) continue;
                const auto* query=q+(start+j)*q_stride; double block_max=-std::numeric_limits<double>::infinity();
                for(std::size_t k=k0;k<visible;++k) {
                    double dot=0;const auto* key=keys+k*kv_stride;
#ifdef ENGINE_OPS_X86
                    // Match the existing strided path's double-precision AVX2
                    // dot product, with a scalar fallback on other CPUs.
                    static const bool avx=cpu_features().avx2;
                    if(avx && width>=16)dot=dot_attention_avx(query,key,width);
                    else
#endif
                    for(std::size_t d=0;d<width;++d)dot+=double(query[d])*key[d];
                    const double score=dot*scale; if(!std::isfinite(score))return false;
                    scores[k-k0]=score; block_max=std::max(block_max,score);
                }
                const double new_max=std::max(maxima[j],block_max);
                const double old_scale=std::isinf(maxima[j])?0.0:std::exp(maxima[j]-new_max);
                totals[j]*=old_scale; auto* dst=accum+j*width;
                for(std::size_t d=0;d<width;++d)dst[d]*=old_scale;
                for(std::size_t k=k0;k<visible;++k) {
                    const double weight=std::exp(scores[k-k0]-new_max); totals[j]+=weight;
                    const auto* v=values+k*kv_stride;
                    for(std::size_t d=0;d<width;++d)dst[d]+=weight*v[d];
                }
                maxima[j]=new_max;
            }
        }
        for(std::size_t j=0;j<count;++j) for(std::size_t d=0;d<width;++d)
            out[(start+j)*q_stride+d]=float(accum[j*width+d]/totals[j]);
    }
    return true;
}
KVCache::KVCache(std::size_t width, std::size_t capacity) : width_(width), capacity_(capacity) {
    if (!width || !capacity || width > std::numeric_limits<std::size_t>::max() / capacity)
        throw std::invalid_argument("invalid KV cache dimensions");
    // Backing storage grows with use; logical capacity remains fixed.
}
bool KVCache::append(const float* key, const float* value) {
    if (length_ == capacity_ || !key || !value) return false;
    const auto needed=(length_+1)*width_;
    std::vector<float> key_copy,value_copy;
    if(needed>keys_.size() || needed>values_.size()) {
        // Inputs may refer to existing cache entries, whose addresses can move.
        const auto in=[&](const float* p,const std::vector<float>& v){
            if(v.empty())return false;std::less<const float*> less;
            return !less(p,v.data()) && less(p,v.data()+v.size());
        };
        if(in(key,keys_) || in(key,values_)){key_copy.assign(key,key+width_);key=key_copy.data();}
        if(in(value,keys_) || in(value,values_)){value_copy.assign(value,value+width_);value=value_copy.data();}
        const auto allocated=std::min(keys_.size(),values_.size())/width_;
        const auto next=allocated==0?std::min<std::size_t>(8,capacity_):allocated+std::min(allocated,capacity_-allocated);
        keys_.resize(next*width_);values_.resize(next*width_);
    }
    std::copy_n(key, width_, keys_.data() + length_ * width_);
    std::copy_n(value, width_, values_.data() + length_ * width_);
    ++length_; return true;
}
bool KVCache::rewind(std::size_t length) {
    if (length > length_) return false;
    length_ = length; return true;
}
void KVCache::reset() { length_ = 0; }
}

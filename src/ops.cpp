#include "engine/ops.h"
#include "engine/cpu.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <random>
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
#ifdef ENGINE_OPS_X86
__attribute__((target("avx2,fma")))
static inline __m256 exp256_fma(__m256 x) {
    // Cephes single-precision exp polynomial (~1 ulp), clamped to avoid overflow.
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, z, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
__attribute__((target("avx")))
static inline __m256 exp256_avx1(__m256 x) {
    // Xeon E5-2470 (Sandy Bridge-EN) fallback: AVX1 only, no FMA/AVX2.
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_sub_ps(x, _mm256_mul_ps(fx, _mm256_set1_ps(0.693359375f)));
    x = _mm256_sub_ps(x, _mm256_mul_ps(fx, _mm256_set1_ps(-2.12194440e-4f)));
    __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, z), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    // Avoid AVX2 256-bit integer ops: split to 128-bit SSE2 lanes for shift/add.
    __m256i fi = _mm256_cvtps_epi32(fx);
    __m128i lo = _mm_slli_epi32(_mm_add_epi32(_mm256_castsi256_si128(fi), _mm_set1_epi32(127)), 23);
    __m128i hi = _mm_slli_epi32(_mm_add_epi32(_mm256_extractf128_si256(fi, 1), _mm_set1_epi32(127)), 23);
    __m256 e = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_castsi128_ps(lo)), _mm_castsi128_ps(hi), 1);
    return _mm256_mul_ps(y, e);
}
__attribute__((target("avx2,fma")))
static void rms_norm_avx2_fma(const float* x, const float* weight, float* out, std::size_t n, float epsilon, bool ggml_float_mean) {
    // Four independent __m256d accumulators hide Zen 3's 4-cycle FMA latency across 2 FP pipes.
    __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256d x0 = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        const __m256d x1 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4));
        const __m256d x2 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 8));
        const __m256d x3 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 12));
        a0 = _mm256_fmadd_pd(x0, x0, a0);
        a1 = _mm256_fmadd_pd(x1, x1, a1);
        a2 = _mm256_fmadd_pd(x2, x2, a2);
        a3 = _mm256_fmadd_pd(x3, x3, a3);
    }
    a0 = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3));
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, a0);
    double sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) sum += double(x[i]) * double(x[i]);
    const float scale = ggml_float_mean ? (1.f / std::sqrt(float(sum / double(n)) + epsilon))
                                        : float(1.0 / std::sqrt(sum / double(n) + epsilon));
    const __m256 vs = _mm256_set1_ps(scale);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vs), _mm256_loadu_ps(weight + i)));
    }
    for (; i < n; ++i) out[i] = x[i] * scale * weight[i];
}
__attribute__((target("avx")))
static void rms_norm_avx1(const float* x, const float* weight, float* out, std::size_t n, float epsilon, bool ggml_float_mean) {
    __m256d a0 = _mm256_setzero_pd(), a1 = a0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d x0 = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        const __m256d x1 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4));
        a0 = _mm256_add_pd(a0, _mm256_mul_pd(x0, x0));
        a1 = _mm256_add_pd(a1, _mm256_mul_pd(x1, x1));
    }
    a0 = _mm256_add_pd(a0, a1);
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, a0);
    double sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) sum += double(x[i]) * double(x[i]);
    const float scale = ggml_float_mean ? (1.f / std::sqrt(float(sum / double(n)) + epsilon))
                                        : float(1.0 / std::sqrt(sum / double(n) + epsilon));
    const __m256 vs = _mm256_set1_ps(scale);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vs), _mm256_loadu_ps(weight + i)));
    }
    for (; i < n; ++i) out[i] = x[i] * scale * weight[i];
}
__attribute__((target("avx2,fma")))
static void silu_multiply_avx2_fma(const float* gate, const float* up, float* out, std::size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 d = _mm256_add_ps(one, exp256_fma(_mm256_sub_ps(zero, g)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_div_ps(g, d), _mm256_loadu_ps(up + i)));
    }
    for (; i < n; ++i) {
        const float g = gate[i];
        const float sigmoid = g >= 0 ? 1.f / (1.f + std::exp(-g)) : std::exp(g) / (1.f + std::exp(g));
        out[i] = g * sigmoid * up[i];
    }
}
__attribute__((target("avx")))
static void silu_multiply_avx1(const float* gate, const float* up, float* out, std::size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 d = _mm256_add_ps(one, exp256_avx1(_mm256_sub_ps(zero, g)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_div_ps(g, d), _mm256_loadu_ps(up + i)));
    }
    for (; i < n; ++i) {
        const float g = gate[i];
        const float sigmoid = g >= 0 ? 1.f / (1.f + std::exp(-g)) : std::exp(g) / (1.f + std::exp(g));
        out[i] = g * sigmoid * up[i];
    }
}
#endif
bool rms_norm(const float* x, const float* weight, float* out, std::size_t n, float epsilon) {
    if (!n || !(epsilon > 0) || !std::isfinite(epsilon)) return false;
#ifdef ENGINE_OPS_X86
    static const bool has_avx2 = cpu_features().avx2 && cpu_features().fma;
    static const bool has_avx1 = cpu_features().avx;
    if (n >= 16) {
        if (has_avx2) { rms_norm_avx2_fma(x, weight, out, n, epsilon, false); return true; }
        if (has_avx1) { rms_norm_avx1(x, weight, out, n, epsilon, false); return true; }
    }
#endif
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i) sum += double(x[i]) * x[i];
    const float scale = float(1.0 / std::sqrt(sum / double(n) + epsilon));
    for (std::size_t i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
    return true;
}
bool rms_norm_ggml(const float* x,const float* weight,float* out,std::size_t n,float epsilon) {
    if(!x||!weight||!out||!n||!(epsilon>0)||!std::isfinite(epsilon))return false;
#ifdef ENGINE_OPS_X86
    static const bool has_avx2 = cpu_features().avx2 && cpu_features().fma;
    static const bool has_avx1 = cpu_features().avx;
    if (n >= 16) {
        if (has_avx2) { rms_norm_avx2_fma(x, weight, out, n, epsilon, true); return true; }
        if (has_avx1) { rms_norm_avx1(x, weight, out, n, epsilon, true); return true; }
    }
#endif
    double sum=0;for(std::size_t i=0;i<n;++i){float square=x[i]*x[i];sum+=square;}
    const float mean=float(sum/double(n)),scale=1.f/std::sqrt(mean+epsilon);
    for(std::size_t i=0;i<n;++i)out[i]=x[i]*scale*weight[i];return true;
}
bool rope_interleaved(float* x, std::size_t n, std::size_t position, float base) {
    if (!n || n % 2 || !(base > 0) || !std::isfinite(base)) return false;
    // Geometric recurrence avoids calling std::pow() on every pair (Zen 3 friendly).
    const double step = std::pow(double(base), -2.0 / double(n));
    double inv_freq = 1.0;
    const double pos_d = double(position);
    for (std::size_t i = 0; i < n; i += 2) {
        const double theta = pos_d * inv_freq;
        const float c = float(std::cos(theta)), s = float(std::sin(theta));
        const float a = x[i], b = x[i + 1];
        x[i] = a * c - b * s;
        x[i + 1] = a * s + b * c;
        inv_freq *= step;
    }
    return true;
}
#ifdef ENGINE_OPS_X86
__attribute__((target("avx2,fma")))
static void rope_qwen35_apply_avx2_fma(float* x, std::size_t half, float theta, float step, float freq_scale) {
    alignas(32) float cv[128], sv[128];
    for (std::size_t i = 0; i < half; ++i) {
        const float t = theta * freq_scale;
        cv[i] = std::cos(t);
        sv[i] = std::sin(t);
        theta *= step;
    }
    std::size_t i = 0;
    for (; i + 8 <= half; i += 8) {
        const __m256 a = _mm256_loadu_ps(x + i);
        const __m256 b = _mm256_loadu_ps(x + i + half);
        const __m256 c = _mm256_load_ps(cv + i);
        const __m256 s = _mm256_load_ps(sv + i);
        _mm256_storeu_ps(x + i, _mm256_fnmadd_ps(b, s, _mm256_mul_ps(a, c)));
        _mm256_storeu_ps(x + i + half, _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
    }
    for (; i < half; ++i) {
        const float a = x[i], b = x[i + half], c = cv[i], s = sv[i];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}
#endif
bool rope_qwen35_text(float* x,std::size_t width,std::size_t n,std::size_t position,float base,float freq_scale) {
    if(!x||!n||n%2||n>width||!(base>0)||!std::isfinite(base)||!(freq_scale>0)||!std::isfinite(freq_scale))return false;
    // ggml advances theta in float, rather than evaluating each power anew.
    const std::size_t half = n / 2;
    float theta = float(position), step = std::pow(base, -2.f / float(n));
#ifdef ENGINE_OPS_X86
    static const bool has_avx2 = cpu_features().avx2 && cpu_features().fma;
    if (has_avx2 && half >= 8 && half <= 128) {
        rope_qwen35_apply_avx2_fma(x, half, theta, step, freq_scale);
        return true;
    }
#endif
    for(std::size_t i=0;i<half;++i){float t=theta*freq_scale,c=std::cos(t),s=std::sin(t),a=x[i],b=x[i+half];x[i]=a*c-b*s;x[i+half]=a*s+b*c;theta*=step;}
    return true;
}
void silu_multiply(const float* gate, const float* up, float* out, std::size_t n) {
#ifdef ENGINE_OPS_X86
    static const bool has_avx2 = cpu_features().avx2 && cpu_features().fma;
    static const bool has_avx1 = cpu_features().avx;
    if (n >= 8) {
        if (has_avx2) { silu_multiply_avx2_fma(gate, up, out, n); return; }
        if (has_avx1) { silu_multiply_avx1(gate, up, out, n); return; }
    }
#endif
    for (std::size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        // Equivalent stable sigmoid branches avoid exponential overflow.
        const float sigmoid = g >= 0 ? 1.f / (1.f + std::exp(-g)) : std::exp(g) / (1.f + std::exp(g));
        out[i] = g * sigmoid * up[i];
    }
}
#ifdef ENGINE_OPS_X86
__attribute__((target("avx2,fma")))
static double dot_attention_avx2_fma(const float* q,const float* k,std::size_t width) {
    __m256d a0=_mm256_setzero_pd(),a1=a0,a2=a0,a3=a0;std::size_t i=0;
    for(;i+16<=width;i+=16){
        a0=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q+i)),_mm256_cvtps_pd(_mm_loadu_ps(k+i)),a0);
        a1=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q+i+4)),_mm256_cvtps_pd(_mm_loadu_ps(k+i+4)),a1);
        a2=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q+i+8)),_mm256_cvtps_pd(_mm_loadu_ps(k+i+8)),a2);
        a3=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q+i+12)),_mm256_cvtps_pd(_mm_loadu_ps(k+i+12)),a3);
    }
    a0=_mm256_add_pd(_mm256_add_pd(a0,a1),_mm256_add_pd(a2,a3));
    for(;i+4<=width;i+=4)a0=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(q+i)),_mm256_cvtps_pd(_mm_loadu_ps(k+i)),a0);
    alignas(32) double tmp[4];_mm256_store_pd(tmp,a0);double sum=(tmp[0]+tmp[1])+(tmp[2]+tmp[3]);
    for(;i<width;++i)sum+=double(q[i])*k[i];
    return sum;
}
__attribute__((target("avx")))
static double dot_attention_avx1(const float* q,const float* k,std::size_t width) {
    __m256d a0=_mm256_setzero_pd(),a1=a0;std::size_t i=0;
    for(;i+8<=width;i+=8){
        a0=_mm256_add_pd(a0,_mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(q+i)),_mm256_cvtps_pd(_mm_loadu_ps(k+i))));
        a1=_mm256_add_pd(a1,_mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(q+i+4)),_mm256_cvtps_pd(_mm_loadu_ps(k+i+4))));
    }
    a0=_mm256_add_pd(a0,a1);
    for(;i+4<=width;i+=4)a0=_mm256_add_pd(a0,_mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(q+i)),_mm256_cvtps_pd(_mm_loadu_ps(k+i))));
    alignas(32) double tmp[4];_mm256_store_pd(tmp,a0);double sum=(tmp[0]+tmp[1])+(tmp[2]+tmp[3]);
    for(;i<width;++i)sum+=double(q[i])*k[i];
    return sum;
}
static inline double dot_attention_avx(const float* q,const float* k,std::size_t width) {
    static const bool has_fma = cpu_features().avx2 && cpu_features().fma;
    if (has_fma) return dot_attention_avx2_fma(q, k, width);
    return dot_attention_avx1(q, k, width);
}
__attribute__((target("avx2,fma")))
static void axpy_attention_avx2_fma(double* dst,const float* v,double w,std::size_t width) {
    const __m256d vw=_mm256_set1_pd(w);std::size_t i=0;
    for(;i+16<=width;i+=16){
        _mm256_storeu_pd(dst+i,   _mm256_fmadd_pd(vw,_mm256_cvtps_pd(_mm_loadu_ps(v+i)),   _mm256_loadu_pd(dst+i)));
        _mm256_storeu_pd(dst+i+4, _mm256_fmadd_pd(vw,_mm256_cvtps_pd(_mm_loadu_ps(v+i+4)), _mm256_loadu_pd(dst+i+4)));
        _mm256_storeu_pd(dst+i+8, _mm256_fmadd_pd(vw,_mm256_cvtps_pd(_mm_loadu_ps(v+i+8)), _mm256_loadu_pd(dst+i+8)));
        _mm256_storeu_pd(dst+i+12,_mm256_fmadd_pd(vw,_mm256_cvtps_pd(_mm_loadu_ps(v+i+12)),_mm256_loadu_pd(dst+i+12)));
    }
    for(;i+4<=width;i+=4)
        _mm256_storeu_pd(dst+i,_mm256_fmadd_pd(vw,_mm256_cvtps_pd(_mm_loadu_ps(v+i)),_mm256_loadu_pd(dst+i)));
    for(;i<width;++i) dst[i]+=w*double(v[i]);
}
__attribute__((target("avx")))
static void axpy_attention_avx1(double* dst,const float* v,double w,std::size_t width) {
    const __m256d vw=_mm256_set1_pd(w);std::size_t i=0;
    for(;i+8<=width;i+=8){
        _mm256_storeu_pd(dst+i,  _mm256_add_pd(_mm256_loadu_pd(dst+i),  _mm256_mul_pd(vw,_mm256_cvtps_pd(_mm_loadu_ps(v+i)))));
        _mm256_storeu_pd(dst+i+4,_mm256_add_pd(_mm256_loadu_pd(dst+i+4),_mm256_mul_pd(vw,_mm256_cvtps_pd(_mm_loadu_ps(v+i+4)))));
    }
    for(;i+4<=width;i+=4)
        _mm256_storeu_pd(dst+i,_mm256_add_pd(_mm256_loadu_pd(dst+i),_mm256_mul_pd(vw,_mm256_cvtps_pd(_mm_loadu_ps(v+i)))));
    for(;i<width;++i) dst[i]+=w*double(v[i]);
}
static inline void axpy_attention_avx(double* dst,const float* v,double w,std::size_t width) {
    static const bool has_fma = cpu_features().avx2 && cpu_features().fma;
    if (has_fma) axpy_attention_avx2_fma(dst, v, w, width);
    else axpy_attention_avx1(dst, v, w, width);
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
        static const bool avx=cpu_features().avx;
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
#ifdef ENGINE_OPS_X86
        static const bool avx=cpu_features().avx;
        if(avx && width>=16) axpy_attention_avx(sums,row,weight,width);
        else
#endif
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
bool attention_gqa_head_blocked(const float* query,const float* keys,const float* values,
                                float* out,double* scores,std::size_t length,
                                std::size_t q_heads,std::size_t kv_heads,
                                std::size_t head_dim,std::size_t q_stride,
                                std::size_t kv_stride) {
    const auto max_sz=std::numeric_limits<std::size_t>::max();
    if(!query || !keys || !values || !out || !length || !q_heads || !kv_heads ||
       !head_dim || (q_heads%kv_heads)!=0) return false;
    if(q_heads>max_sz/head_dim || kv_heads>max_sz/head_dim) return false;
    const std::size_t q_width=q_heads*head_dim, kv_width=kv_heads*head_dim;
    if(q_stride<q_width || kv_stride<kv_width || length>max_sz-head_dim ||
       (length-1)>(max_sz-kv_width)/kv_stride) return false;
    const std::size_t group=q_heads/kv_heads;
    if(group>max_sz/(length+head_dim)) return false;
    std::vector<double> internal_scratch;
    double* buf=scores;
    if(!buf){ internal_scratch.resize(group*(length+head_dim)); buf=internal_scratch.data(); }
    const double scale=1.0/std::sqrt(double(head_dim));
    // Reorder loop to (kv_head, key_pos, group_member) so each K and V row is
    // loaded into L1 once and reused across all `group` query heads.
    std::vector<double> maxima(group), denoms(group);
    for(std::size_t kh=0;kh<kv_heads;++kh) {
        const std::size_t h_base=kh*group;
        std::fill(maxima.begin(),maxima.end(),-std::numeric_limits<double>::infinity());
        std::fill(denoms.begin(),denoms.end(),0.0);
        double* const s_base=buf;
        double* const a_base=buf+group*length;
        std::fill_n(a_base,group*head_dim,0.0);
        for(std::size_t t=0;t<length;++t) {
            const float* const key=keys+t*kv_stride+kh*head_dim;
            for(std::size_t g=0;g<group;++g) {
                const float* const q=query+(h_base+g)*head_dim;
                double sum=0;
#ifdef ENGINE_OPS_X86
                static const bool avx=cpu_features().avx;
                if(avx && head_dim>=16) sum=dot_attention_avx(q,key,head_dim);
                else
#endif
                for(std::size_t i=0;i<head_dim;++i) sum+=double(q[i])*key[i];
                const double sc=sum*scale;
                if(!std::isfinite(sc)) return false;
                s_base[g*length+t]=sc;
                if(sc>maxima[g]) maxima[g]=sc;
            }
        }
        for(std::size_t g=0;g<group;++g) {
            double* const sg=s_base+g*length;
            const double m=maxima[g];
            double d=0.0;
            for(std::size_t t=0;t<length;++t) { const double w=std::exp(sg[t]-m); sg[t]=w; d+=w; }
            denoms[g]=d;
        }
        for(std::size_t t=0;t<length;++t) {
            const float* const val=values+t*kv_stride+kh*head_dim;
            for(std::size_t g=0;g<group;++g) {
                const double w=s_base[g*length+t];
                double* const dst=a_base+g*head_dim;
#ifdef ENGINE_OPS_X86
                static const bool avx=cpu_features().avx;
                if(avx && head_dim>=16) axpy_attention_avx(dst,val,w,head_dim);
                else
#endif
                for(std::size_t i=0;i<head_dim;++i) dst[i]+=w*double(val[i]);
            }
        }
        for(std::size_t g=0;g<group;++g) {
            const double d=denoms[g];
            const double* const src=a_base+g*head_dim;
            float* const dst=out+(h_base+g)*head_dim;
            for(std::size_t i=0;i<head_dim;++i) dst[i]=float(src[i]/d);
        }
    }
    return true;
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
                static const bool avx=cpu_features().avx;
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
        static const bool avx = cpu_features().avx;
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
        static const bool avx = cpu_features().avx;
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
#ifdef ENGINE_OPS_X86
        static const bool avx = cpu_features().avx;
        if(avx && width >= 16) axpy_attention_avx(sums, row, w, width);
        else
#endif
        for(std::size_t i = 0; i < width; ++i) sums[i] += w * row[i];
    }
    for(auto t = std::max(sinks, roll_lo); t < total; ++t) {
        const double w = scores[t];
        if(w == 0.0) continue;
        const auto* row = values + t * stride;
#ifdef ENGINE_OPS_X86
        static const bool avx = cpu_features().avx;
        if(avx && width >= 16) axpy_attention_avx(sums, row, w, width);
        else
#endif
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
                    static const bool avx = cpu_features().avx;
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
                    static const bool avx = cpu_features().avx;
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
                    static const bool avx=cpu_features().avx;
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
#ifdef ENGINE_OPS_X86
                    static const bool avx=cpu_features().avx;
                    if(avx && width>=16) axpy_attention_avx(dst,v,weight,width);
                    else
#endif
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
// Planar-inspired 4-bit KV quantization (NOT the upstream kernel).
// Deterministic seeded 2D block rotations + Gaussian Lloyd-Max 16-level codebook
// (ported offline from bench/kv_planar_probe.cpp; estimation machinery, not a
// lossless format). One L2 norm per kv-head slice, then nibble-packed indices,
// 2 components per byte.
static const std::vector<double>& turboq4_centroids() {
    static const std::vector<double> c = []() {
        std::vector<double> cents(16);
        for (int i = 0; i < 16; ++i) cents[i] = -3.5 + 7.0 * (i + 0.5) / 16;
        const double invsqrt2 = 1 / std::sqrt(2.0), invroot2pi = 1 / std::sqrt(2 * std::acos(-1.0));
        for (int it = 0; it < 200; ++it) {
            auto old = cents;
            for (int i = 0; i < 16; ++i) {
                double a = i ? (old[i-1]+old[i])/2 : -10.5;
                double b = i < 15 ? (old[i]+old[i+1])/2 : 10.5;
                double mass = 0.5 * (std::erf(b * invsqrt2) - std::erf(a * invsqrt2));
                if (mass > 1e-15) cents[i] = invroot2pi * (std::exp(-a*a/2) - std::exp(-b*b/2)) / mass;
            }
        }
        return cents;
    }();
    return c;
}
static std::vector<std::pair<double,double>> turboq4_trig(std::size_t blocks) {
    if(blocks==0) return {};
    // Cached by pair count: identical angles for every position and cache.
    static std::unordered_map<std::size_t,std::vector<std::pair<double,double>> > cache;
    auto it = cache.find(blocks);
    if(it != cache.end()) return it->second;
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(0, 2 * std::acos(-1.0));
    std::vector<std::pair<double,double>> out;
    out.reserve(blocks);
    for (std::size_t i = 0; i < blocks; ++i) { const double a = dist(gen); out.emplace_back(std::cos(a), std::sin(a)); }
    cache.emplace(blocks, out);
    return out;
}
static bool turboq4_quantize(const float* x, std::size_t n, float* norm_out, std::uint8_t* packed) {
    double norm = 0;
    for (std::size_t i = 0; i < n; ++i) norm += double(x[i]) * x[i];
    norm = std::sqrt(norm);
    *norm_out = float(norm);
    std::fill(packed, packed + (n + 1) / 2, 0);
    if (norm < 1e-8) return true;
    const auto& cents = turboq4_centroids();
    auto trig = turboq4_trig((n + 1) / 2);
    const double scale = std::sqrt(double(n));
    for (std::size_t i = 0; i < n; i += 2) {
        const double cs = trig[i / 2].first, sn = trig[i / 2].second;
        double a = x[i] / norm, b = (i + 1 < n ? x[i + 1] / norm : 0.0);
        double w1 = (cs * a - sn * b) * scale, w2 = (sn * a + cs * b) * scale;
        int bi = 0;
        for (int j = 1; j < 16; ++j) if (std::abs(w1 - cents[j]) < std::abs(w1 - cents[bi])) bi = j;
        int bj = 0;
        for (int j = 1; j < 16; ++j) if (std::abs(w2 - cents[j]) < std::abs(w2 - cents[bj])) bj = j;
        packed[i / 2] = static_cast<std::uint8_t>((bi << 4) | bj);
    }
    return true;
}
static bool turboq4_dequantize(const std::uint8_t* packed, std::size_t n, float norm, float* out) {
    if (norm < 1e-8) { std::fill(out, out + n, 0.0f); return true; }
    const auto& cents = turboq4_centroids();
    auto trig = turboq4_trig((n + 1) / 2);
    const double scale = std::sqrt(double(n));
    for (std::size_t i = 0; i < n; i += 2) {
        double u = cents[packed[i / 2] >> 4] / scale * norm;
        double v = cents[packed[i / 2] & 0xF] / scale * norm;
        const double cs = trig[i / 2].first, sn = trig[i / 2].second;
        out[i] = float(cs * u + sn * v);
        if (i + 1 < n) out[i + 1] = float(-sn * u + cs * v);
    }
    return true;
}
KVCache::KVCache(std::size_t width, std::size_t capacity, KVPrecision precision, std::size_t head_dim)
    : width_(width), capacity_(capacity), precision_(precision) {
    if (!width || !capacity || width > std::numeric_limits<std::size_t>::max() / capacity)
        throw std::invalid_argument("invalid KV cache dimensions");
    head_dim_ = head_dim ? head_dim : width_;
    if (head_dim_ > width || width % head_dim_)
        throw std::invalid_argument("invalid TurboQ4 head dimension");
    kv_heads_ = width / head_dim_;
    pack_head_ = (head_dim_ + 1) / 2;
    // Backing storage grows with use; logical capacity remains fixed.
}
static std::size_t kv_cache_next_capacity(std::size_t allocated, std::size_t capacity) {
    if (allocated == 0) return std::min(std::size_t(8), capacity);
    return allocated + std::min(allocated, capacity - allocated);
}
const float* KVCache::keys() const {
    if (precision_ != KVPrecision::FP32) return nullptr;
    return keys_.data();
}
const float* KVCache::values() const {
    if (precision_ != KVPrecision::FP32) return nullptr;
    return values_.data();
}
bool KVCache::dequantize_head_range(std::size_t kv_head, std::size_t start, std::size_t length, float* scratch) const {
    if (precision_ != KVPrecision::TurboQ4 || kv_head >= kv_heads_ || !scratch || length == 0 ||
        start + length > length_ || length > std::numeric_limits<std::size_t>::max() / head_dim_)
        return false;
    for (std::size_t t = start; t < start + length; ++t) {
        const std::size_t off = t * kv_heads_ + kv_head;
        turboq4_dequantize(k_pack_.data() + off * pack_head_, head_dim_, k_norms_[off],
                           scratch + (t - start) * head_dim_);
    }
    return true;
}
bool KVCache::dequantize_value_head_range(std::size_t kv_head, std::size_t start, std::size_t length, float* scratch) const {
    if (precision_ != KVPrecision::TurboQ4 || kv_head >= kv_heads_ || !scratch || length == 0 ||
        start + length > length_ || length > std::numeric_limits<std::size_t>::max() / head_dim_)
        return false;
    for (std::size_t t = start; t < start + length; ++t) {
        const std::size_t off = t * kv_heads_ + kv_head;
        turboq4_dequantize(v_pack_.data() + off * pack_head_, head_dim_, v_norms_[off],
                           scratch + (t - start) * head_dim_);
    }
    return true;
}
bool KVCache::dequantize_full(std::vector<float>& keys, std::vector<float>& values) const {
    if (precision_ != KVPrecision::TurboQ4) {
        const auto count = length_ * width_;
        keys.assign(keys_.data(), keys_.data() + count);
        values.assign(values_.data(), values_.data() + count);
        return true;
    }
    const std::size_t need = length_ * width_;
    keys.resize(need); values.resize(need);
    for (std::size_t t = 0; t < length_; ++t) {
        for (std::size_t h = 0; h < kv_heads_; ++h) {
            // Per-position, per-kv-head slice dequantized into the full view.
            float* krow = keys.data() + t * width_ + h * head_dim_;
            float* vrow = values.data() + t * width_ + h * head_dim_;
            const std::size_t off = t * kv_heads_ + h;
            turboq4_dequantize(k_pack_.data() + off * pack_head_, head_dim_, k_norms_[off], krow);
            turboq4_dequantize(v_pack_.data() + off * pack_head_, head_dim_, v_norms_[off], vrow);
        }
    }
    return true;
}
bool KVCache::append(const float* key, const float* value) {
    if (length_ == capacity_ || !key || !value) return false;
    if (precision_ == KVPrecision::TurboQ4) {
        const auto need = length_ + 1;
        // Per-kv-head slice: one norm + one pack per head per position.
        k_norms_.resize(need * kv_heads_); v_norms_.resize(need * kv_heads_);
        k_pack_.resize(need * kv_heads_ * pack_head_); v_pack_.resize(need * kv_heads_ * pack_head_);
        for (std::size_t h = 0; h < kv_heads_; ++h) {
            const std::size_t off = length_ * kv_heads_ + h;
            turboq4_quantize(key + h * head_dim_, head_dim_, &k_norms_[off],
                             k_pack_.data() + off * pack_head_);
            turboq4_quantize(value + h * head_dim_, head_dim_, &v_norms_[off],
                             v_pack_.data() + off * pack_head_);
        }
        ++length_; return true;
    }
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
        const auto next=kv_cache_next_capacity(allocated,capacity_);
        keys_.resize(next*width_);values_.resize(next*width_);
    }
    std::copy_n(key, width_, keys_.data() + length_ * width_);
    std::copy_n(value, width_, values_.data() + length_ * width_);
    ++length_; return true;
}
bool KVCache::rewind(std::size_t length) {
    if (length > length_) return false;
    length_ = length;
    if (precision_ == KVPrecision::TurboQ4) {
        // Trim packed storage to the live length.
        k_norms_.resize(length * kv_heads_); v_norms_.resize(length * kv_heads_);
        k_pack_.resize(length * kv_heads_ * pack_head_); v_pack_.resize(length * kv_heads_ * pack_head_);
    }
    return true;
}
void KVCache::reset() {
    length_ = 0;
    if (precision_ == KVPrecision::TurboQ4) {
        k_norms_.clear(); v_norms_.clear(); k_pack_.clear(); v_pack_.clear();
    }
}
std::uint64_t KVCache::storage_bytes() const {
    if (precision_ == KVPrecision::TurboQ4) {
        return std::uint64_t(length_) * kv_heads_ * (sizeof(float) + pack_head_) * 2;
    }
    return std::uint64_t(length_) * width_ * sizeof(float) * 2;
}
void KVCache::set_precision(KVPrecision precision) {
    if (precision_ == precision) return;
    if (length_) throw std::logic_error("reset before changing KV cache precision");
    precision_ = precision;
    keys_.clear(); values_.clear();
    k_norms_.clear(); v_norms_.clear(); k_pack_.clear(); v_pack_.clear();
}
// ---------------------------------------------------------------------------
// TurboQ4 packed-read attention kernels.
// Identical two-pass arithmetic to the FP32 attention kernels (scores pass,
// then weighted-V pass); the cache is read via dequantize_head_range/
// dequantize_value_head_range so the engine never retains a full FP32 view.
// Memory: packed storage + scratch_k/v (chunk * head_dim) + scores.
bool attention_strided_packed(const float* query, const KVCache& cache, std::size_t kv_head,
                              float* out, double* scores, std::size_t length,
                              std::size_t chunk, float* scratch_k, float* scratch_v) {
    const auto head_dim = cache.head_dim();
    if (!query || !out || !scores || !scratch_k || !scratch_v || !length || !head_dim ||
        chunk == 0 || kv_head >= cache.kv_heads() || length > cache.size() ||
        cache.precision() != KVPrecision::TurboQ4) return false;
    const double scale = 1.0 / std::sqrt(double(head_dim));
    double maximum = -std::numeric_limits<double>::infinity();
    for (std::size_t start = 0; start < length;) {
        const auto take = std::min(chunk, length - start);
        if (!cache.dequantize_head_range(kv_head, start, take, scratch_k)) return false;
        for (std::size_t t = 0; t < take; ++t) {
            double sum = 0; const auto* key = scratch_k + t * head_dim;
#ifdef ENGINE_OPS_X86
            static const bool avx = cpu_features().avx;
            if(avx && head_dim >= 16) sum = dot_attention_avx(query, key, head_dim); else
#endif
            for (std::size_t i = 0; i < head_dim; ++i) sum += double(query[i]) * key[i];
            scores[start + t] = sum * scale;
            if (!std::isfinite(scores[start + t])) return false;
            maximum = std::max(maximum, scores[start + t]);
        }
        start += take;
    }
    double denom = 0.0;
    auto* sums = scores + length; std::fill_n(sums, head_dim, 0.0);
    for (std::size_t start = 0; start < length;) {
        const auto take = std::min(chunk, length - start);
        if (!cache.dequantize_value_head_range(kv_head, start, take, scratch_v)) return false;
        for (std::size_t t = 0; t < take; ++t) {
            const double w = std::exp(scores[start + t] - maximum);
            denom += w;
            const auto* row = scratch_v + t * head_dim;
            for (std::size_t i = 0; i < head_dim; ++i) sums[i] += w * row[i];
        }
        start += take;
    }
    if (denom <= 0.0) return false;
    for (std::size_t i = 0; i < head_dim; ++i) out[i] = float(sums[i] / denom);
    return true;
}

bool attention_windowed_packed(const float* query, const KVCache& cache, std::size_t kv_head,
                               float* out, double* scores, std::size_t total,
                               std::size_t sinks, std::size_t window,
                               float* scratch_k, float* scratch_v,
                               bool v_prune, double v_margin) {
    const auto head_dim = cache.head_dim();
    if (!query || !out || !scores || !scratch_k || !scratch_v || !total || !head_dim ||
        window < 1 || total > cache.size() || kv_head >= cache.kv_heads() ||
        cache.precision() != KVPrecision::TurboQ4) return false;
    if (!std::isfinite(v_margin)) return false;
    const bool prune = v_prune && v_margin > 0.0;
    const double scale = 1.0 / std::sqrt(double(head_dim));
    const auto sink_hi = std::min(sinks, total);
    const auto roll_lo = (total > window) ? total - window : 0;
    const auto win_lo = std::max(sinks, roll_lo);
    const auto win_count = (total > win_lo) ? total - win_lo : 0;
    // scratch layout: [sinks region | window region]; each position is head_dim.
    double maximum = -std::numeric_limits<double>::infinity();
    if (sink_hi > 0 && !cache.dequantize_head_range(kv_head, 0, sink_hi, scratch_k)) return false;
    if (win_count > 0 && !cache.dequantize_head_range(kv_head, win_lo, win_count, scratch_k + sink_hi * head_dim)) return false;
    for (std::size_t t = 0; t < sink_hi; ++t) {
        double sum = 0; const auto* key = scratch_k + t * head_dim;
#ifdef ENGINE_OPS_X86
        static const bool avx = cpu_features().avx;
        if (avx && head_dim >= 16) sum = dot_attention_avx(query, key, head_dim); else
#endif
        for (std::size_t i = 0; i < head_dim; ++i) sum += double(query[i]) * key[i];
        const double score = sum * scale;
        if (!std::isfinite(score)) return false;
        scores[t] = score; maximum = std::max(maximum, score);
    }
    for (std::size_t t = win_lo; t < total; ++t) {
        double sum = 0; const auto* key = scratch_k + sink_hi * head_dim + (t - win_lo) * head_dim;
#ifdef ENGINE_OPS_X86
        static const bool avx = cpu_features().avx;
        if (avx && head_dim >= 16) sum = dot_attention_avx(query, key, head_dim); else
#endif
        for (std::size_t i = 0; i < head_dim; ++i) sum += double(query[i]) * key[i];
        const double score = sum * scale;
        if (!std::isfinite(score)) return false;
        scores[t] = score; maximum = std::max(maximum, score);
    }
    if (sink_hi > 0 && !cache.dequantize_value_head_range(kv_head, 0, sink_hi, scratch_v)) return false;
    if (win_count > 0 && !cache.dequantize_value_head_range(kv_head, win_lo, win_count, scratch_v + sink_hi * head_dim)) return false;
    double denom = 0.0;
    for (std::size_t t = 0; t < sink_hi; ++t) {
        // Sinks are pinned (never pruned).
        const double w = std::exp(scores[t] - maximum);
        scores[t] = w; denom += w;
    }
    for (std::size_t t = win_lo; t < total; ++t) {
        const double w = prune && scores[t] < maximum - v_margin ? 0.0 : std::exp(scores[t] - maximum);
        scores[t] = w; denom += w;
    }
    if (denom <= 0.0) return false;
    auto* sums = scores + total; std::fill_n(sums, head_dim, 0.0);
    for (std::size_t t = 0; t < sink_hi; ++t) {
        const double w = scores[t];
        if (w == 0.0) continue;
        const auto* row = scratch_v + t * head_dim;
        for (std::size_t i = 0; i < head_dim; ++i) sums[i] += w * row[i];
    }
    for (std::size_t t = win_lo; t < total; ++t) {
        const double w = scores[t];
        if (w == 0.0) continue;
        const auto* row = scratch_v + sink_hi * head_dim + (t - win_lo) * head_dim;
        for (std::size_t i = 0; i < head_dim; ++i) sums[i] += w * row[i];
    }
    for (std::size_t i = 0; i < head_dim; ++i) out[i] = float(sums[i] / denom);
    return true;
}

}

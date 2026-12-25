#include "engine/quant.h"
#include "engine/cpu.h"
#include <cstring>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>
#if !defined(ENGINE_DISABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_QUANT_X86 1
#endif

namespace engine::cpu {
namespace {
} // namespace
float fp16_to_fp32(const std::uint8_t* p) {
    const std::uint32_t h = std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8);
    const std::uint32_t sign = (h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 31, frac = h & 1023, bits;
    if (exp == 0) {
        if (!frac) bits = sign;
        else {
            int e = -14;
            while (!(frac & 1024)) { frac <<= 1; --e; }
            bits = sign | (std::uint32_t(e + 127) << 23) | ((frac & 1023) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (frac << 13);
    else bits = sign | ((exp + 112) << 23) | (frac << 13);
    float result; std::memcpy(&result, &bits, sizeof(result)); return result;
}
// GGUF PTQ1_0 is a 128-value ternary block: 24 five-trit bytes,
// two four-trit bytes, followed by a little-endian binary16 scale.
bool dequant_ptq1_0_block(const std::uint8_t* p,float* out) {
    if(!p || !out)return false;
    const float scale=fp16_to_fp32(p+26);
    constexpr unsigned powers[]={1,3,9,27,81};
    std::size_t dst=0;
    for(std::size_t group=0;group<2;++group) {
        const std::size_t width=group==0?16:8,base=group==0?0:16;
        for(unsigned n=0;n<5;++n)for(std::size_t j=0;j<width;++j) {
            const auto q=std::uint8_t(unsigned(p[base+j])*powers[n]);
            out[dst++]=float(int((unsigned(q)*3)>>8)-1)*scale;
        }
    }
    for(unsigned n=0;n<4;++n)for(std::size_t j=0;j<2;++j) {
        const auto q=std::uint8_t(unsigned(p[24+j])*powers[n]);
        out[dst++]=float(int((unsigned(q)*3)>>8)-1)*scale;
    }
    return true;
}
#ifdef ENGINE_QUANT_X86
__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void gemv_ptq1_0_avx512(const std::uint8_t* weights, const float* input, float* output,
                               std::size_t rows, std::size_t cols);
__attribute__((target("avx2,fma,f16c")))
static void gemv_ptq1_0_avx2(const std::uint8_t* weights, const float* input, float* output,
                             std::size_t rows, std::size_t cols);
#endif
bool gemv_ptq1_0(const std::uint8_t* weights,const float* input,float* output,std::size_t rows,std::size_t cols) {
    const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%128 || (rows && cols && (!weights || !input)) || (rows && !output) ||
       (cols/128 && rows>max/(cols/128)) || rows*(cols/128)>max/28)return false;
    if(!rows) return true;
    if(!cols) { std::fill_n(output, rows, 0.0f); return true; }
#ifdef ENGINE_QUANT_X86
    const auto& f = cpu_features();
    static const bool use_avx512 = f.avx512f && f.avx512bw && f.avx512vl && f.f16c;
    static const bool use_avx2 = f.avx2 && f.fma && f.f16c;
    if (use_avx512) { gemv_ptq1_0_avx512(weights, input, output, rows, cols); return true; }
    if (use_avx2) { gemv_ptq1_0_avx2(weights, input, output, rows, cols); return true; }
#endif
    for(std::size_t r=0;r<rows;++r) {
        float sum=0;
        for(std::size_t b=0;b<cols/128;++b) {
            float values[128];dequant_ptq1_0_block(weights+(r*(cols/128)+b)*28,values);
            for(std::size_t j=0;j<128;++j)sum+=values[j]*input[b*128+j];
        }
        output[r]=sum;
    }
    return true;
}
#ifdef ENGINE_QUANT_X86
__attribute__((target("avx2,fma")))
static void pack_q8_blocks_avx(const float* x,Q8ActivationBlock* out,std::size_t blocks) {
    const auto absmask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const auto infinity=_mm256_set1_ps(std::numeric_limits<float>::infinity());
    const auto c127=_mm256_set1_ps(127.f),half=_mm256_set1_ps(.5f);
    for(std::size_t b=0;b<blocks;++b){
        const float* p=x+b*32;__m256 v[4],a[4];__m256 mx=_mm256_setzero_ps();
        for(int j=0;j<4;++j){v[j]=_mm256_loadu_ps(p+8*j);a[j]=_mm256_and_ps(v[j],absmask);
            if(_mm256_movemask_ps(_mm256_cmp_ps(a[j],infinity,_CMP_LT_OQ))!=255)throw std::invalid_argument("non-finite Q8 activation");
            mx=_mm256_max_ps(mx,a[j]);}
        alignas(32) float lanes[8];_mm256_store_ps(lanes,mx);float max=0;for(float k:lanes)max=std::max(max,k);
        auto& dst=out[b];dst.scale=max/127.f;if(max>0 && dst.scale==0)dst.scale=std::numeric_limits<float>::denorm_min();dst.sum=0;
        if(max==0){std::fill_n(dst.values,32,std::int8_t(0));dst.affine_sum=0;continue;}
        const auto vmax=_mm256_set1_ps(max);
        for(int j=0;j<4;++j){
            auto z=_mm256_mul_ps(_mm256_div_ps(v[j],vmax),c127);
            auto sign=_mm256_andnot_ps(absmask,z);auto signedhalf=_mm256_or_ps(half,sign);
            const auto ints=_mm256_cvttps_epi32(_mm256_add_ps(z,signedhalf));
            const auto i16=_mm_packs_epi32(_mm256_castsi256_si128(ints),_mm256_extracti128_si256(ints,1));
            const auto i8=_mm_packs_epi16(i16,i16);_mm_storel_epi64(reinterpret_cast<__m128i*>(dst.values+8*j),i8);
        }
        for(int j=0;j<32;++j)dst.sum+=dst.values[j];
        dst.affine_sum=dst.scale*dst.sum;
    }
}
#endif
std::vector<Q8ActivationBlock> pack_q8_activations(const float* x,std::size_t count,std::size_t cols) {
    if(cols%32 || (count && cols && !x) || (cols && count>std::numeric_limits<std::size_t>::max()/cols))
        throw std::invalid_argument("invalid Q8 activation dimensions");
    std::vector<Q8ActivationBlock> result(count*(cols/32));
#ifdef ENGINE_QUANT_X86
    static const bool use_avx=cpu_features().avx2 && cpu_features().fma;
    if(use_avx){pack_q8_blocks_avx(x,result.data(),result.size());return result;}
#endif
    for(std::size_t b=0;b<result.size();++b) {
        auto& out=result[b];float max=0;
        for(std::size_t j=0;j<32;++j) {const auto v=x[b*32+j];if(!std::isfinite(v))throw std::invalid_argument("non-finite Q8 activation");max=std::max(max,std::abs(v));}
        out.scale=max/127.f; if(max>0 && out.scale==0) out.scale=std::numeric_limits<float>::denorm_min();out.sum=0;
        for(std::size_t j=0;j<32;++j) {int q=max?int(std::round((x[b*32+j]/max)*127.f)):0;q=std::max(-127,std::min(127,q));out.values[j]=std::int8_t(q);out.sum+=q;}
        out.affine_sum=out.scale*out.sum;
    }
    return result;
}
// IEEE binary32 to binary16 round-to-nearest-even. Returns the raw binary16
// bits (inf/nan -> binary16 infinity, matching the repo's existing behavior).
static std::uint16_t fp16_bits(float v) {
    std::uint32_t x;std::memcpy(&x,&v,4);const auto sign=std::uint16_t((x>>16)&0x8000);int exp=int((x>>23)&255)-127;std::uint32_t mant=x&0x7fffff;std::uint16_t h;
    if(exp>15) h=std::uint16_t(sign|0x7c00);
    else if(exp>=-14){auto bits=mant>>13,rem=mant&8191;if(rem>4096 || (rem==4096 && (bits&1)))++bits;auto e=unsigned(exp+15);if(bits==1024){bits=0;++e;}h=std::uint16_t(sign|(e<<10)|bits);}
    else if(exp<-25) h=sign;
    else {mant|=0x800000;const int shift=-exp-1;auto bits=mant>>shift,rem=mant&((1u<<shift)-1),half=1u<<(shift-1);if(rem>half || (rem==half && (bits&1)))++bits;h=std::uint16_t(sign|bits);}
    return h;
}
// IEEE binary32 to binary16 round-to-nearest-even, then back to float.
static float round_fp16(float v) {
    const std::uint16_t h=fp16_bits(v);
    const std::uint8_t p[2]={std::uint8_t(h),std::uint8_t(h>>8)};
    return fp16_to_fp32(p);
}
float fp32_to_fp16(float v) {
    const std::uint16_t h=fp16_bits(v);
    const std::uint8_t p[2]={std::uint8_t(h),std::uint8_t(h>>8)};
    return fp16_to_fp32(p);
}
std::uint16_t fp32_to_fp16_bits(float v) { return fp16_bits(v); }
#ifdef ENGINE_QUANT_X86
__attribute__((target("avx2")))
static void ggml_pack_block_avx(const float* input,float inv,bool k_format,Q8ActivationBlock& block) {
    const auto vi=_mm256_set1_ps(inv),signmask=_mm256_set1_ps(-0.0f),half=_mm256_set1_ps(.5f),one=_mm256_set1_ps(1.f);
    for(int j=0;j<32;j+=8){auto z=_mm256_mul_ps(_mm256_loadu_ps(input+j),vi);__m256 rounded;
        if(k_format)rounded=_mm256_round_ps(z,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
        else {const auto trunc=_mm256_round_ps(z,_MM_FROUND_TO_ZERO|_MM_FROUND_NO_EXC);
            const auto diff=_mm256_andnot_ps(signmask,_mm256_sub_ps(z,trunc));
            const auto inc=_mm256_and_ps(_mm256_cmp_ps(diff,half,_CMP_GE_OQ),_mm256_or_ps(one,_mm256_and_ps(signmask,z)));
            rounded=_mm256_add_ps(trunc,inc);}
        auto i=_mm256_cvttps_epi32(rounded);const auto i16=_mm_packs_epi32(_mm256_castsi256_si128(i),_mm256_extracti128_si256(i,1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(block.values+j),_mm_packs_epi16(i16,i16));
    }
    block.sum=0;for(int j=0;j<32;++j)block.sum+=block.values[j];
}
#endif
std::vector<Q8ActivationBlock> pack_ggml_q8_activations(const float* x,std::size_t count,std::size_t cols,bool k_format) {
    if((k_format?cols%256:cols%32) || (count && cols && !x) || (cols && count>std::numeric_limits<std::size_t>::max()/cols))throw std::invalid_argument("invalid ggml Q8 dimensions");
    std::vector<Q8ActivationBlock> out(count*(cols/32));const auto group=k_format?256u:32u;
    for(std::size_t t=0;t<count;++t)for(std::size_t start=0;start<cols;start+=group){
        const float* p=x+t*cols+start;float amax=0,signedmax=0;
        for(unsigned j=0;j<group;++j){float v=p[j];if(!std::isfinite(v))throw std::invalid_argument("non-finite ggml Q8 input");if(std::abs(v)>amax){amax=std::abs(v);signedmax=v;}}
        const float d=k_format?(amax?1.f/(-127.f/signedmax):0.f):amax/127.f;
        const float inv=k_format?(amax?-127.f/signedmax:0.f):(d?1.f/d:0.f);
        if(!std::isfinite(inv))throw std::invalid_argument("ggml Q8 scale overflow");
        for(unsigned sub=0;sub<group/32;++sub){auto& block=out[t*(cols/32)+start/32+sub];block.scale=k_format?d:round_fp16(d);block.sum=0;
#ifdef ENGINE_QUANT_X86
            static const bool use_avx=cpu_features().avx2;
            if(use_avx){ggml_pack_block_avx(p+sub*32,inv,k_format,block);block.affine_sum=block.scale*block.sum;continue;}
#endif
            for(unsigned j=0;j<32;++j){const float v=p[sub*32+j]*inv;int q=k_format?int(std::nearbyint(v)):int(std::round(v));q=std::max(-128,std::min(127,q));block.values[j]=std::int8_t(q);block.sum+=q;}
            block.affine_sum=block.scale*block.sum;
        }
    }return out;
}
std::vector<Q8ActivationBlock> pack_ggml_cpu_q8_activations(const float* x,std::size_t count,std::size_t cols){
    auto out=pack_ggml_q8_activations(x,count,cols,false);
#ifdef ENGINE_QUANT_X86
    if(cpu_features().avx2){
        for(std::size_t b=0;b<out.size();++b){const float* p=x+b*32;float amax=0;for(int j=0;j<32;++j)amax=std::max(amax,std::abs(p[j]));
            const float inv=amax?127.f/amax:0.f;
            ggml_pack_block_avx(p,inv,true,out[b]);
            out[b].affine_sum=out[b].scale*out[b].sum;
        }
    }
#endif
    return out;
}
std::vector<Q8ActivationBlock> pack_ggml_q8_1_activations(const float* x,std::size_t count,std::size_t cols){
    auto out=pack_ggml_q8_activations(x,count,cols,false);
    for(std::size_t b=0;b<out.size();++b){float amax=0;for(int j=0;j<32;++j)amax=std::max(amax,std::abs(x[b*32+j]));
        out[b].affine_sum=round_fp16(float(out[b].sum)*(amax/127.f));}
    return out;
}
namespace {
template <bool q4>
bool gemv(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = q4 ? 18 : 34;
    if (cols % 32 || (cols / 32 && rows > std::numeric_limits<std::size_t>::max() / (cols / 32)) ||
        (rows * (cols / 32) > std::numeric_limits<std::size_t>::max() / bytes)) return false;
    const auto blocks = cols / 32;
    for (std::size_t r = 0; r < rows; ++r) {
        float sum = 0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const float d = fp16_to_fp32(p);
            if constexpr (q4) {
                for (std::size_t j = 0; j < 16; ++j) {
                    sum += d * (int(p[2+j] & 15) - 8) * x[b*32+j];
                    sum += d * (int(p[2+j] >> 4) - 8) * x[b*32+j+16];
                }
            } else {
                for (std::size_t j = 0; j < 32; ++j) {
                    const int v = p[2+j] < 128 ? p[2+j] : int(p[2+j]) - 256;
                    sum += d * v * x[b*32+j];
                }
            }
        }
        y[r] = sum;
    }
    return true;
}
}
bool dequant_32_block(std::uint32_t type, const std::uint8_t* p, float* out) {
    if ((type != 6 && type != 7 && type != 20) || !p || !out) return false;
    const float scale=fp16_to_fp32(p);
    if (type==20) {
        constexpr int table[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        for (std::size_t j=0;j<16;++j) {
            out[j]=scale*table[p[2+j]&15]; out[j+16]=scale*table[p[2+j]>>4];
        }
    } else {
        const float offset=type==7?fp16_to_fp32(p+2):0;
        const auto* high=p+(type==7?4:2); const auto* low=high+4;
        for (std::size_t j=0;j<32;++j) {
            const int nibble=j<16?low[j]&15:low[j-16]>>4;
            const int hi=(high[j/8]>>(j%8))&1;
            const int v=(nibble|(hi<<4))-(type==6?16:0);
            out[j]=scale*v+offset;
        }
    }
    return true;
}
bool dequant_k_block(std::uint32_t type, const std::uint8_t* p, float* out) {
    if ((type != 10 && type != 11 && type != 12 && type != 13 && type != 14 && type != 23) || !p || !out) return false;
    if (type == 11) {
        // GGUF Q3_K (110 bytes): hmask[32], qs[64], scales[12], fp16 d (108..109).
        const auto* masks = p; const auto* qs = p + 32; const auto* scales = p + 96;
        const float d = fp16_to_fp32(p + 108);
        for (std::size_t group = 0; group < 16; ++group) {
            const unsigned lo = (scales[group % 8] >> (group < 8 ? 0 : 4)) & 15;
            const unsigned hi = (scales[8 + group % 4] >> (2 * (group / 4))) & 3;
            const float scale = d * (int(lo | (hi << 4)) - 32);
            const std::size_t half_index = group / 8, chunk = (group % 8) / 2, first_lane = (group % 2) * 16;
            const auto* packed = qs + half_index * 32 + first_lane;
            const auto* high = masks + first_lane;
            const auto mask = 1u << (half_index * 4 + chunk);
            for (std::size_t i = 0; i < 16; ++i) {
                const int q = int((packed[i] >> (2 * chunk)) & 3) - ((high[i] & mask) ? 0 : 4);
                out[group * 16 + i] = scale * float(q);
            }
        }
        return true;
    }
    if(type==10) {
        // GGUF Q2_K (84 bytes): scales[16], qs[64], fp16 d (80..81), fp16 dmin (82..83).
        const auto* scales=p; const auto* qs=p+16;
        const float d=fp16_to_fp32(p+80), dmin=fp16_to_fp32(p+82);
        std::size_t is=0, out_i=0;
        for(std::size_t chunk=0;chunk<2;++chunk) {
            const auto* q=qs+chunk*32;
            for(unsigned shift=0;shift<8;shift+=2) {
                const float dl0=d*float(scales[is]&15), ml0=dmin*float(scales[is]>>4); ++is;
                for(std::size_t l=0;l<16;++l) out[out_i++]=dl0*float((q[l]>>shift)&3)-ml0;
                const float dl1=d*float(scales[is]&15), ml1=dmin*float(scales[is]>>4); ++is;
                for(std::size_t l=16;l<32;++l) out[out_i++]=dl1*float((q[l]>>shift)&3)-ml1;
            }
        }
        return true;
    }
    if(type==23){
        constexpr int table[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        const float d=fp16_to_fp32(p);const unsigned high=unsigned(p[2])|(unsigned(p[3])<<8);
        for(std::size_t group=0;group<8;++group){const unsigned ls=((p[4+group/2]>>(4*(group%2)))&15)|(((high>>(2*group))&3)<<4);const float scale=d*(int(ls)-32);const auto* q=p+8+group*16;
            for(std::size_t j=0;j<16;++j){out[group*32+j]=scale*table[q[j]&15];out[group*32+j+16]=scale*table[q[j]>>4];}}
        return true;
    }
    if (type == 12 || type == 13) {
        const float d=fp16_to_fp32(p), dmin=fp16_to_fp32(p+2);
        const auto* scales=p+4;
        const auto* high=type==13?p+16:nullptr;
        const auto* low=p+(type==13?48:16);
        for (std::size_t i=0;i<256;++i) {
            const auto group=i/32;
            const int sc=group<4 ? scales[group]&63 : (scales[group+4]&15)|((scales[group-4]>>6)<<4);
            const int mn=group<4 ? scales[group+4]&63 : (scales[group+4]>>4)|((scales[group]>>6)<<4);
            const auto lane=i%32;
            const auto packed=low[(group/2)*32+lane];
            int q=group%2 ? packed>>4 : packed&15;
            if (high && (high[lane] & (1u<<group))) q+=16;
            out[i]=d*sc*q-dmin*mn;
        }
    } else {
        const auto* low=p; const auto* high=p+128; const auto* scales=p+192;
        const float d=fp16_to_fp32(p+208);
        for (std::size_t i=0;i<256;++i) {
            const auto half=i/128, local=i%128, part=local/32, lane=local%32;
            const auto v=low[half*64+(part%2)*32+lane];
            const int lo=part<2 ? v&15 : v>>4;
            const int hi=(high[half*32+lane]>>(2*part))&3;
            const auto raw=scales[half*8+part*2+lane/16];
            const int scale=raw<128?int(raw):int(raw)-256;
            out[i]=d*scale*((lo|(hi<<4))-32);
        }
    }
    return true;
}
bool gemv_iq4_xs_scalar(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=136,block=256;const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%block || (cols/block && rows>max/(cols/block)) || rows*(cols/block)>max/bytes)return false;
    for(std::size_t r=0;r<rows;++r){float sum=0;for(std::size_t b=0;b<cols/block;++b){float w[block];dequant_k_block(23,a+(r*(cols/block)+b)*bytes,w);for(std::size_t j=0;j<block;++j)sum+=w[j]*x[b*block+j];}y[r]=sum;}
    return true;
}
bool gemv_q3_k_scalar(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = 110;
    if (cols % 256 || (cols / 256 && rows > std::numeric_limits<std::size_t>::max() / (cols / 256)) ||
        rows * (cols / 256) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    const auto blocks = cols / 256;
    for (std::size_t r = 0; r < rows; ++r) {
        float sum = 0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const auto* masks = p; const auto* qs = p + 32; const auto* scales = p + 96;
            const float d = fp16_to_fp32(p + 108);
            // Scales are shared by 16 values. Decode each once per group,
            // preserving the scalar element and accumulation order exactly.
            for (std::size_t group=0;group<16;++group) {
                const unsigned lo=(scales[group%8] >> (group<8 ? 0 : 4)) & 15;
                const unsigned hi=(scales[8+group%4] >> (2*(group/4))) & 3;
                const float scale=d*(int(lo | (hi<<4))-32);
                const std::size_t half_index=group/8,chunk=(group%8)/2,first_lane=(group%2)*16;
                const auto* packed=qs+half_index*32+first_lane;
                const auto* high=masks+first_lane;
                const auto mask=1u<<(half_index*4+chunk);
                for(std::size_t i=0;i<16;++i){
                    const int q=int((packed[i]>>(2*chunk))&3)-((high[i]&mask)?0:4);
                    sum+=scale*q*x[b*256+group*16+i];
                }
            }
        }
        y[r] = sum;
    }
    return true;
}
bool gemv_q4_0_scalar(const std::uint8_t* a, const float* x, float* y, std::size_t r, std::size_t c) { return gemv<true>(a,x,y,r,c); }
bool gemv_q8_0_scalar(const std::uint8_t* a, const float* x, float* y, std::size_t r, std::size_t c) { return gemv<false>(a,x,y,r,c); }
namespace {
template<int type> bool gemv_k_scalar(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=type==13?176:210;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) || rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes)return false;
    for(std::size_t r=0;r<rows;++r){float sum=0;for(std::size_t b=0;b<cols/256;++b){float values[256];dequant_k_block(type,a+(r*(cols/256)+b)*bytes,values);for(std::size_t j=0;j<256;++j)sum+=values[j]*x[b*256+j];}y[r]=sum;}return true;
}
}
bool gemv_q5_k_scalar(const std::uint8_t* a,const float* x,float* y,std::size_t r,std::size_t c){return gemv_k_scalar<13>(a,x,y,r,c);}
bool gemv_q6_k_scalar(const std::uint8_t* a,const float* x,float* y,std::size_t r,std::size_t c){return gemv_k_scalar<14>(a,x,y,r,c);}
namespace {
template<bool affine>
bool q5_scalar(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=affine?24:22;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    for(std::size_t r=0;r<rows;++r) {
        float sum=0;
        for(std::size_t b=0;b<cols/32;++b) {
            float values[32]; dequant_32_block(affine?7:6,a+(r*(cols/32)+b)*bytes,values);
            for(std::size_t j=0;j<32;++j) sum+=values[j]*x[b*32+j];
        }
        y[r]=sum;
    }
    return true;
}
}
bool gemv_q5_0_scalar(const std::uint8_t* a,const float* x,float* y,std::size_t r,std::size_t c) { return q5_scalar<false>(a,x,y,r,c); }
bool gemv_q5_1_scalar(const std::uint8_t* a,const float* x,float* y,std::size_t r,std::size_t c) { return q5_scalar<true>(a,x,y,r,c); }
bool gemv_q4_k_scalar(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=144;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) ||
       rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    for(std::size_t r=0;r<rows;++r) {
        float sum=0;
        for(std::size_t b=0;b<cols/256;++b) {
            float values[256]; dequant_k_block(12,a+(r*(cols/256)+b)*bytes,values);
            for(std::size_t j=0;j<256;++j) sum+=values[j]*x[b*256+j];
        }
        y[r]=sum;
    }
    return true;
}
bool gemv_iq4_nl_scalar(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=18;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    for(std::size_t r=0;r<rows;++r) {
        float sum=0;
        for(std::size_t b=0;b<cols/32;++b) {
            float values[32]; dequant_32_block(20,a+(r*(cols/32)+b)*bytes,values);
            for(std::size_t j=0;j<32;++j) sum+=values[j]*x[b*32+j];
        }
        y[r]=sum;
    }
    return true;
}
#ifdef ENGINE_QUANT_X86
namespace {
bool has_avx2_fma() {
    return cpu_features().avx2 && cpu_features().fma;
}
__attribute__((target("avx2,fma")))
float sum8(__m256 value) {
    alignas(32) float lanes[8]; _mm256_store_ps(lanes,value);
    float sum=0; for(float v:lanes) sum+=v; return sum;
}
// F16C conversion is used only in runtime-dispatched F16C kernels.
__attribute__((target("avx2,fma,f16c"),always_inline))
static inline float fp16_to_fp32_f16c(const std::uint8_t* p) {
    std::uint16_t h; std::memcpy(&h,p,sizeof(h)); return _cvtsh_ss(h);
}
template<bool affine>
__attribute__((target("avx2,fma")))
bool gemv_q5_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=affine?24:22;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const auto blocks=cols/32;
    const auto mask=_mm_set1_epi8(15); const auto lanes=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for(std::size_t r=0;r<rows;++r) {
        __m256 sums[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes; const auto* high=p+(affine?4:2);
            const std::uint32_t bits=std::uint32_t(high[0])|(std::uint32_t(high[1])<<8)|(std::uint32_t(high[2])<<16)|(std::uint32_t(high[3])<<24);
            const auto bitsvec=_mm256_set1_epi32(static_cast<int>(bits));
            const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+4));
            const auto low=_mm_and_si128(raw,mask), upper=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
            const auto scale=_mm256_set1_ps(fp16_to_fp32(p));
            const auto offset=_mm256_set1_ps(affine?fp16_to_fp32(p+2):0);
            for(int g=0;g<4;++g) {
                auto bytes16=g<2?low:upper;
                if(g%2) bytes16=_mm_srli_si128(bytes16,8);
                auto q=_mm256_cvtepu8_epi32(bytes16);
                const auto shift=_mm256_add_epi32(lanes,_mm256_set1_epi32(g*8));
                const auto hi=_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bitsvec,shift),_mm256_set1_epi32(1)),4);
                q=_mm256_or_si256(q,hi);
                if constexpr(!affine) q=_mm256_sub_epi32(q,_mm256_set1_epi32(16));
                const auto v=_mm256_add_ps(_mm256_mul_ps(scale,_mm256_cvtepi32_ps(q)),offset);
                sums[g]=_mm256_fmadd_ps(v,_mm256_loadu_ps(x+b*32+g*8),sums[g]);
            }
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(sums[0],sums[1]),_mm256_add_ps(sums[2],sums[3])));
    }
    return true;
}
template<bool affine>
__attribute__((target("avx2,fma")))
bool gemv2_q5_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=affine?24:22;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes || rows>std::numeric_limits<std::size_t>::max()/2 || cols>std::numeric_limits<std::size_t>::max()/2) return false;
    const auto blocks=cols/32;
    const auto mask=_mm_set1_epi8(15); const auto lanes=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for(std::size_t r=0;r<rows;++r) {
        __m256 sums[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        __m256 sums2[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes; const auto* high=p+(affine?4:2);
            const std::uint32_t bits=std::uint32_t(high[0])|(std::uint32_t(high[1])<<8)|(std::uint32_t(high[2])<<16)|(std::uint32_t(high[3])<<24);
            const auto bitsvec=_mm256_set1_epi32(static_cast<int>(bits));
            const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+4));
            const auto low=_mm_and_si128(raw,mask), upper=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
            const auto scale=_mm256_set1_ps(fp16_to_fp32(p));
            const auto offset=_mm256_set1_ps(affine?fp16_to_fp32(p+2):0);
            for(int g=0;g<4;++g) {
                auto bytes16=g<2?low:upper;
                if(g%2) bytes16=_mm_srli_si128(bytes16,8);
                auto q=_mm256_cvtepu8_epi32(bytes16);
                const auto shift=_mm256_add_epi32(lanes,_mm256_set1_epi32(g*8));
                const auto hi=_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bitsvec,shift),_mm256_set1_epi32(1)),4);
                q=_mm256_or_si256(q,hi);
                if constexpr(!affine) q=_mm256_sub_epi32(q,_mm256_set1_epi32(16));
                const auto v=_mm256_add_ps(_mm256_mul_ps(scale,_mm256_cvtepi32_ps(q)),offset);
                sums[g]=_mm256_fmadd_ps(v,_mm256_loadu_ps(x+b*32+g*8),sums[g]);
                sums2[g]=_mm256_fmadd_ps(v,_mm256_loadu_ps(x+cols+b*32+g*8),sums2[g]);
            }
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(sums[0],sums[1]),_mm256_add_ps(sums[2],sums[3])));
        y[rows+r]=sum8(_mm256_add_ps(_mm256_add_ps(sums2[0],sums2[1]),_mm256_add_ps(sums2[2],sums2[3])));
    }
    return true;
}
template<bool affine>
__attribute__((target("avx2,fma,f16c")))
bool gemv2_q5_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=affine?24:22;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes || rows>std::numeric_limits<std::size_t>::max()/2 || cols>std::numeric_limits<std::size_t>::max()/2) return false;
    const auto blocks=cols/32;
    const auto mask=_mm_set1_epi8(15); const auto lanes=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for(std::size_t r=0;r<rows;++r) {
        __m256 sums[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        __m256 sums2[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes; const auto* high=p+(affine?4:2);
            const std::uint32_t bits=std::uint32_t(high[0])|(std::uint32_t(high[1])<<8)|(std::uint32_t(high[2])<<16)|(std::uint32_t(high[3])<<24);
            const auto bitsvec=_mm256_set1_epi32(static_cast<int>(bits));
            const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+4));
            const auto low=_mm_and_si128(raw,mask), upper=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
            const auto scale=_mm256_set1_ps(fp16_to_fp32_f16c(p));
            const auto offset=_mm256_set1_ps(affine?fp16_to_fp32_f16c(p+2):0);
            for(int g=0;g<4;++g) {
                auto bytes16=g<2?low:upper;
                if(g%2) bytes16=_mm_srli_si128(bytes16,8);
                auto q=_mm256_cvtepu8_epi32(bytes16);
                const auto shift=_mm256_add_epi32(lanes,_mm256_set1_epi32(g*8));
                const auto hi=_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bitsvec,shift),_mm256_set1_epi32(1)),4);
                q=_mm256_or_si256(q,hi);
                if constexpr(!affine) q=_mm256_sub_epi32(q,_mm256_set1_epi32(16));
                const auto v=_mm256_add_ps(_mm256_mul_ps(scale,_mm256_cvtepi32_ps(q)),offset);
                sums[g]=_mm256_fmadd_ps(v,_mm256_loadu_ps(x+b*32+g*8),sums[g]);
                sums2[g]=_mm256_fmadd_ps(v,_mm256_loadu_ps(x+cols+b*32+g*8),sums2[g]);
            }
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(sums[0],sums[1]),_mm256_add_ps(sums[2],sums[3])));
        y[rows+r]=sum8(_mm256_add_ps(_mm256_add_ps(sums2[0],sums2[1]),_mm256_add_ps(sums2[2],sums2[3])));
    }
    return true;
}
template<int type>
__attribute__((target("avx2,fma")))
bool gemv_k_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=type==13?176:210;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) || rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes)return false;
    const auto mask15=_mm256_set1_epi8(15),mask3=_mm256_set1_epi8(3),zero=_mm256_setzero_si256();
    for(std::size_t r=0;r<rows;++r){__m256 sum[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<cols/256;++b){const auto* p=a+(r*(cols/256)+b)*bytes;
            const float d=fp16_to_fp32(p+(type==13?0:208));
            const float dmin=type==13?fp16_to_fp32(p+2):0.f;
            const __m256i q5_hi=type==13?_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+16)):zero;
            for(std::size_t g=0;g<8;++g){__m256i q;float scale0,scale1,offset=0;
                if constexpr(type==13){const auto* sc=p+4;const int sca=g<4?sc[g]&63:(sc[g+4]&15)|((sc[g-4]>>6)<<4);
                    const int mn=g<4?sc[g+4]&63:(sc[g+4]>>4)|((sc[g]>>6)<<4);
                    scale0=scale1=d*sca;offset=dmin*mn;
                    auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+48+(g/2)*32));
                    if(g%2)lo=_mm256_srli_epi16(lo,4);
                    lo=_mm256_and_si256(lo,mask15);
                    const auto selected=_mm256_and_si256(q5_hi,_mm256_set1_epi8(static_cast<char>(1u<<g)));
                    q=_mm256_or_si256(lo,_mm256_andnot_si256(_mm256_cmpeq_epi8(selected,zero),_mm256_set1_epi8(16)));
                }else{const auto half=g/4,part=g%4;auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+half*64+(part%2)*32));
                    if(part>=2)lo=_mm256_srli_epi16(lo,4);
                    lo=_mm256_and_si256(lo,mask15);
                    auto hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+128+half*32));
                    hi=_mm256_and_si256(_mm256_srlv_epi32(hi,_mm256_set1_epi32(2*part)),mask3);
                    q=_mm256_sub_epi8(_mm256_or_si256(lo,_mm256_slli_epi16(hi,4)),_mm256_set1_epi8(32));
                    const auto* scales=p+192+half*8+part*2;const int s0=scales[0]<128?scales[0]:int(scales[0])-256;const int s1=scales[1]<128?scales[1]:int(scales[1])-256;
                    scale0=d*s0;scale1=d*s1;
                }
                const auto low=_mm256_castsi256_si128(q),high=_mm256_extracti128_si256(q,1);const auto* v=x+b*256+g*32;
                for(int k=0;k<4;++k){auto lane=k<2?low:high;if(k%2)lane=_mm_srli_si128(lane,8);
                    const auto ints=type==13?_mm256_cvtepu8_epi32(lane):_mm256_cvtepi8_epi32(lane);
                    auto w=_mm256_mul_ps(_mm256_cvtepi32_ps(ints),_mm256_set1_ps(k<2?scale0:scale1));
                    if constexpr(type==13)w=_mm256_sub_ps(w,_mm256_set1_ps(offset));
                    sum[k]=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+8*k),sum[k]);}
            }
        }y[r]=sum8(_mm256_add_ps(_mm256_add_ps(sum[0],sum[1]),_mm256_add_ps(sum[2],sum[3])));
    }return true;
}
template<int type>
__attribute__((target("avx2,fma,f16c")))
bool gemv_k_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=type==13?176:210;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) || rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes)return false;
    const auto mask15=_mm256_set1_epi8(15),mask3=_mm256_set1_epi8(3),zero=_mm256_setzero_si256();
    for(std::size_t r=0;r<rows;++r){__m256 sum[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<cols/256;++b){const auto* p=a+(r*(cols/256)+b)*bytes;
            const float d=fp16_to_fp32_f16c(p+(type==13?0:208));
            const float dmin=type==13?fp16_to_fp32_f16c(p+2):0.f;
            const __m256i q5_hi=type==13?_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+16)):zero;
            for(std::size_t g=0;g<8;++g){__m256i q;float scale0,scale1,offset=0;
                if constexpr(type==13){const auto* sc=p+4;const int sca=g<4?sc[g]&63:(sc[g+4]&15)|((sc[g-4]>>6)<<4);
                    const int mn=g<4?sc[g+4]&63:(sc[g+4]>>4)|((sc[g]>>6)<<4);
                    scale0=scale1=d*sca;offset=dmin*mn;
                    auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+48+(g/2)*32));
                    if(g%2)lo=_mm256_srli_epi16(lo,4);
                    lo=_mm256_and_si256(lo,mask15);
                    const auto selected=_mm256_and_si256(q5_hi,_mm256_set1_epi8(static_cast<char>(1u<<g)));
                    q=_mm256_or_si256(lo,_mm256_andnot_si256(_mm256_cmpeq_epi8(selected,zero),_mm256_set1_epi8(16)));
                }else{const auto half=g/4,part=g%4;auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+half*64+(part%2)*32));
                    if(part>=2)lo=_mm256_srli_epi16(lo,4);
                    lo=_mm256_and_si256(lo,mask15);
                    auto hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+128+half*32));
                    hi=_mm256_and_si256(_mm256_srlv_epi32(hi,_mm256_set1_epi32(2*part)),mask3);
                    q=_mm256_sub_epi8(_mm256_or_si256(lo,_mm256_slli_epi16(hi,4)),_mm256_set1_epi8(32));
                    const auto* scales=p+192+half*8+part*2;const int s0=scales[0]<128?scales[0]:int(scales[0])-256;const int s1=scales[1]<128?scales[1]:int(scales[1])-256;
                    scale0=d*s0;scale1=d*s1;
                }
                const auto low=_mm256_castsi256_si128(q),high=_mm256_extracti128_si256(q,1);const auto* v=x+b*256+g*32;
                for(int k=0;k<4;++k){auto lane=k<2?low:high;if(k%2)lane=_mm_srli_si128(lane,8);
                    const auto ints=type==13?_mm256_cvtepu8_epi32(lane):_mm256_cvtepi8_epi32(lane);
                    auto w=_mm256_mul_ps(_mm256_cvtepi32_ps(ints),_mm256_set1_ps(k<2?scale0:scale1));
                    if constexpr(type==13)w=_mm256_sub_ps(w,_mm256_set1_ps(offset));
                    sum[k]=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+8*k),sum[k]);}
            }
        }y[r]=sum8(_mm256_add_ps(_mm256_add_ps(sum[0],sum[1]),_mm256_add_ps(sum[2],sum[3])));
    }return true;
}
__attribute__((target("avx2,fma")))
bool gemv_q4_k_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=144;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) ||
       rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const auto blocks=cols/256; const __m128i mask=_mm_set1_epi8(15);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes; const auto* sc=p+4; const auto* qs=p+16;
            const float d=fp16_to_fp32(p), dmin=fp16_to_fp32(p+2);
            for(std::size_t group=0;group<8;++group) {
                const int scale=group<4 ? sc[group]&63 : (sc[group+4]&15)|((sc[group-4]>>6)<<4);
                const int minimum=group<4 ? sc[group+4]&63 : (sc[group+4]>>4)|((sc[group]>>6)<<4);
                const auto vs=_mm256_set1_ps(d*scale), vm=_mm256_set1_ps(dmin*minimum);
                const auto* packed=qs+(group/2)*32;
                auto a0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
                auto a1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed+16));
                if(group%2) { a0=_mm_srli_epi16(a0,4); a1=_mm_srli_epi16(a1,4); }
                a0=_mm_and_si128(a0,mask);a1=_mm_and_si128(a1,mask);
                const auto q0=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a0));
                const auto q1=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a0,8)));
                const auto q2=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a1));
                const auto q3=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a1,8)));
                const auto* v=x+b*256+group*32;
                s0=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vs,q0),vm),_mm256_loadu_ps(v),s0);
                s1=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vs,q1),vm),_mm256_loadu_ps(v+8),s1);
                s2=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vs,q2),vm),_mm256_loadu_ps(v+16),s2);
                s3=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vs,q3),vm),_mm256_loadu_ps(v+24),s3);
            }
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
    }
    return true;
}
__attribute__((target("avx2,fma")))
bool gemv2_q4_k_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=144;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) ||
       rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes || rows>std::numeric_limits<std::size_t>::max()/2 || cols>std::numeric_limits<std::size_t>::max()/2) return false;
    const auto blocks=cols/256; const __m128i mask=_mm_set1_epi8(15);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0,t0=s0,t1=s0,t2=s0,t3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes; const auto* sc=p+4; const auto* qs=p+16;
            const float d=fp16_to_fp32(p), dmin=fp16_to_fp32(p+2);
            for(std::size_t group=0;group<8;++group) {
                const int scale=group<4 ? sc[group]&63 : (sc[group+4]&15)|((sc[group-4]>>6)<<4);
                const int minimum=group<4 ? sc[group+4]&63 : (sc[group+4]>>4)|((sc[group]>>6)<<4);
                const auto vs=_mm256_set1_ps(d*scale), vm=_mm256_set1_ps(dmin*minimum);
                const auto* packed=qs+(group/2)*32;
                auto a0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
                auto a1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed+16));
                if(group%2) { a0=_mm_srli_epi16(a0,4); a1=_mm_srli_epi16(a1,4); }
                a0=_mm_and_si128(a0,mask);a1=_mm_and_si128(a1,mask);
                const auto q0=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a0));
                const auto q1=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a0,8)));
                const auto q2=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a1));
                const auto q3=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a1,8)));
                const auto* v=x+b*256+group*32;
                const auto w0=_mm256_sub_ps(_mm256_mul_ps(vs,q0),vm);
                const auto w1=_mm256_sub_ps(_mm256_mul_ps(vs,q1),vm);
                const auto w2=_mm256_sub_ps(_mm256_mul_ps(vs,q2),vm);
                const auto w3=_mm256_sub_ps(_mm256_mul_ps(vs,q3),vm);
                const auto* z=v+cols;
                s0=_mm256_fmadd_ps(w0,_mm256_loadu_ps(v),s0); s1=_mm256_fmadd_ps(w1,_mm256_loadu_ps(v+8),s1);
                s2=_mm256_fmadd_ps(w2,_mm256_loadu_ps(v+16),s2); s3=_mm256_fmadd_ps(w3,_mm256_loadu_ps(v+24),s3);
                t0=_mm256_fmadd_ps(w0,_mm256_loadu_ps(z),t0); t1=_mm256_fmadd_ps(w1,_mm256_loadu_ps(z+8),t1);
                t2=_mm256_fmadd_ps(w2,_mm256_loadu_ps(z+16),t2); t3=_mm256_fmadd_ps(w3,_mm256_loadu_ps(z+24),t3);
            }
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
        y[rows+r]=sum8(_mm256_add_ps(_mm256_add_ps(t0,t1),_mm256_add_ps(t2,t3)));
    }
    return true;
}
__attribute__((target("avx2,fma")))
bool gemv_iq4_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=18;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    const __m128i mask=_mm_set1_epi8(15);
    const auto blocks=cols/32;
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
            const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
            const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
            const auto v0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            const auto v1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8)));
            const auto v2=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            const auto v3=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8)));
            const auto scale=_mm256_set1_ps(fp16_to_fp32(p)); const auto* v=x+b*32;
            s0=_mm256_fmadd_ps(_mm256_mul_ps(v0,scale),_mm256_loadu_ps(v),s0);
            s1=_mm256_fmadd_ps(_mm256_mul_ps(v1,scale),_mm256_loadu_ps(v+8),s1);
            s2=_mm256_fmadd_ps(_mm256_mul_ps(v2,scale),_mm256_loadu_ps(v+16),s2);
            s3=_mm256_fmadd_ps(_mm256_mul_ps(v3,scale),_mm256_loadu_ps(v+24),s3);
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
    }
    return true;
}
// Decode each IQ4 block once for a pair of independent input vectors.
__attribute__((target("avx2,fma")))
bool gemv2_iq4_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=18;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes || rows>std::numeric_limits<std::size_t>::max()/2 || cols>std::numeric_limits<std::size_t>::max()/2) return false;
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113),mask=_mm_set1_epi8(15);
    const auto blocks=cols/32;
    for(std::size_t r=0;r<rows;++r) {
        __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0,b0=a0,b1=a0,b2=a0,b3=a0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
            const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
            const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
            const auto scale=_mm256_set1_ps(fp16_to_fp32(p));
            const auto v0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),scale);
            const auto v1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8))),scale);
            const auto v2=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),scale);
            const auto v3=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8))),scale);
            const auto* p0=x+b*32; const auto* p1=p0+cols;
            a0=_mm256_fmadd_ps(v0,_mm256_loadu_ps(p0),a0); a1=_mm256_fmadd_ps(v1,_mm256_loadu_ps(p0+8),a1);
            a2=_mm256_fmadd_ps(v2,_mm256_loadu_ps(p0+16),a2); a3=_mm256_fmadd_ps(v3,_mm256_loadu_ps(p0+24),a3);
            b0=_mm256_fmadd_ps(v0,_mm256_loadu_ps(p1),b0); b1=_mm256_fmadd_ps(v1,_mm256_loadu_ps(p1+8),b1);
            b2=_mm256_fmadd_ps(v2,_mm256_loadu_ps(p1+16),b2); b3=_mm256_fmadd_ps(v3,_mm256_loadu_ps(p1+24),b3);
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
        y[rows+r]=sum8(_mm256_add_ps(_mm256_add_ps(b0,b1),_mm256_add_ps(b2,b3)));
    }
    return true;
}
template<bool affine>
__attribute__((target("avx2,fma")))
bool gemm4_q5_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=affine?24:22;const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%32 || rows>max/4 || cols>max/4 || (cols/32 && rows>max/(cols/32)) || rows*(cols/32)>max/bytes)return false;
    const auto blocks=cols/32;const auto mask=_mm_set1_epi8(15);const auto lanes=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;const auto* high=p+(affine?4:2);
            const std::uint32_t bits=std::uint32_t(high[0])|(std::uint32_t(high[1])<<8)|(std::uint32_t(high[2])<<16)|(std::uint32_t(high[3])<<24);
            const auto bv=_mm256_set1_epi32(static_cast<int>(bits));const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+4));
            const auto lo=_mm_and_si128(raw,mask),hi=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
            const auto scale=_mm256_set1_ps(fp16_to_fp32(p)),offset=_mm256_set1_ps(affine?fp16_to_fp32(p+2):0);
            for(int g=0;g<4;++g){
                auto bytes8=g<2?lo:hi;if(g%2)bytes8=_mm_srli_si128(bytes8,8);
                auto q=_mm256_cvtepu8_epi32(bytes8);const auto shift=_mm256_add_epi32(lanes,_mm256_set1_epi32(g*8));
                q=_mm256_or_si256(q,_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bv,shift),_mm256_set1_epi32(1)),4));
                if constexpr(!affine)q=_mm256_sub_epi32(q,_mm256_set1_epi32(16));
                const auto w=_mm256_add_ps(_mm256_mul_ps(scale,_mm256_cvtepi32_ps(q)),offset);const auto* v=x+b*32+g*8;
                s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0);s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2);s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
            }
        }
        y[r]=sum8(s0);y[rows+r]=sum8(s1);y[2*rows+r]=sum8(s2);y[3*rows+r]=sum8(s3);
    }
    return true;
}
template<bool affine>
__attribute__((target("avx2,fma,f16c")))
bool gemm4_q5_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=affine?24:22;const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%32 || rows>max/4 || cols>max/4 || (cols/32 && rows>max/(cols/32)) || rows*(cols/32)>max/bytes)return false;
    const auto blocks=cols/32;const auto mask=_mm_set1_epi8(15);const auto lanes=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;const auto* high=p+(affine?4:2);
            const std::uint32_t bits=std::uint32_t(high[0])|(std::uint32_t(high[1])<<8)|(std::uint32_t(high[2])<<16)|(std::uint32_t(high[3])<<24);
            const auto bv=_mm256_set1_epi32(static_cast<int>(bits));const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+4));
            const auto lo=_mm_and_si128(raw,mask),hi=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
            const auto scale=_mm256_set1_ps(fp16_to_fp32_f16c(p)),offset=_mm256_set1_ps(affine?fp16_to_fp32_f16c(p+2):0);
            for(int g=0;g<4;++g){
                auto bytes8=g<2?lo:hi;if(g%2)bytes8=_mm_srli_si128(bytes8,8);
                auto q=_mm256_cvtepu8_epi32(bytes8);const auto shift=_mm256_add_epi32(lanes,_mm256_set1_epi32(g*8));
                q=_mm256_or_si256(q,_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bv,shift),_mm256_set1_epi32(1)),4));
                if constexpr(!affine)q=_mm256_sub_epi32(q,_mm256_set1_epi32(16));
                const auto w=_mm256_add_ps(_mm256_mul_ps(scale,_mm256_cvtepi32_ps(q)),offset);const auto* v=x+b*32+g*8;
                s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0);s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2);s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
            }
        }
        y[r]=sum8(s0);y[rows+r]=sum8(s1);y[2*rows+r]=sum8(s2);y[3*rows+r]=sum8(s3);
    }
    return true;
}
// Four-token register tile. Each decoded eight-weight vector is reused for
// four independent FP32 activations before advancing to the next group.
template<bool kquant>
__attribute__((target("avx2,fma")))
bool gemm4_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t block=kquant?256:32,bytes=kquant?144:18;
    const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%block || rows>max/4 || cols>max/4 ||
       (cols/block && rows>max/(cols/block)) || rows*(cols/block)>max/bytes) return false;
    const auto blocks=cols/block; const __m128i mask=_mm_set1_epi8(15);
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            if constexpr(!kquant) {
                const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
                const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
                const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
                const auto scale=_mm256_set1_ps(fp16_to_fp32(p));
                for(int g=0;g<4;++g) {
                    auto bytes8=g<2?lo:hi; if(g%2)bytes8=_mm_srli_si128(bytes8,8);
                    const auto w=_mm256_mul_ps(scale,_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes8)));
                    const auto* v=x+b*32+g*8;
                    s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0);
                    s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                    s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2);
                    s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                }
            } else {
                const auto* sc=p+4;const auto* qs=p+16;const float d=fp16_to_fp32(p),dm=fp16_to_fp32(p+2);
                for(std::size_t group=0;group<8;++group) {
                    const int scale=group<4?sc[group]&63:(sc[group+4]&15)|((sc[group-4]>>6)<<4);
                    const int minimum=group<4?sc[group+4]&63:(sc[group+4]>>4)|((sc[group]>>6)<<4);
                    const auto vs=_mm256_set1_ps(d*scale),vm=_mm256_set1_ps(dm*minimum);
                    const auto* packed=qs+(group/2)*32;
                    for(int g=0;g<4;++g) {
                        auto raw=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed+g*8));
                        if(group%2)raw=_mm_srli_epi16(raw,4);
                        raw=_mm_and_si128(raw,mask);
                        const auto w=_mm256_sub_ps(_mm256_mul_ps(vs,_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw))),vm);
                        const auto* v=x+b*256+group*32+g*8;
                        s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0); s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                        s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2); s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                    }
                }
            }
        }
        y[r]=sum8(s0);y[rows+r]=sum8(s1);y[2*rows+r]=sum8(s2);y[3*rows+r]=sum8(s3);
    }
    return true;
}
template<bool kquant>
__attribute__((target("avx2,fma,f16c")))
bool gemm4_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t block=kquant?256:32,bytes=kquant?144:18;
    const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%block || rows>max/4 || cols>max/4 ||
       (cols/block && rows>max/(cols/block)) || rows*(cols/block)>max/bytes) return false;
    const auto blocks=cols/block; const __m128i mask=_mm_set1_epi8(15);
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            if constexpr(!kquant) {
                const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
                const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
                const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
                const auto scale=_mm256_set1_ps(fp16_to_fp32_f16c(p));
                for(int g=0;g<4;++g) {
                    auto bytes8=g<2?lo:hi; if(g%2)bytes8=_mm_srli_si128(bytes8,8);
                    const auto w=_mm256_mul_ps(scale,_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes8)));
                    const auto* v=x+b*32+g*8;
                    s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0);
                    s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                    s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2);
                    s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                }
            } else {
                const auto* sc=p+4;const auto* qs=p+16;const float d=fp16_to_fp32_f16c(p),dm=fp16_to_fp32_f16c(p+2);
                // Adjacent groups share packed bytes (low/high nibbles).
                // Decode both from one load while retaining group/FMA order.
                for(std::size_t pair=0;pair<4;++pair) {
                    const auto* packed=qs+pair*32;
                    const auto a0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
                    const auto a1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed+16));
                    for(std::size_t side=0;side<2;++side) {
                        const auto group=pair*2+side;
                        const int scale=group<4?sc[group]&63:(sc[group+4]&15)|((sc[group-4]>>6)<<4);
                        const int minimum=group<4?sc[group+4]&63:(sc[group+4]>>4)|((sc[group]>>6)<<4);
                        const auto vs=_mm256_set1_ps(d*scale),vm=_mm256_set1_ps(dm*minimum);
                        auto lo=side?_mm_srli_epi16(a0,4):a0;
                        auto hi=side?_mm_srli_epi16(a1,4):a1;
                        lo=_mm_and_si128(lo,mask);hi=_mm_and_si128(hi,mask);
                        for(int g=0;g<4;++g) {
                            auto raw=g<2?lo:hi;if(g%2)raw=_mm_srli_si128(raw,8);
                            const auto w=_mm256_sub_ps(_mm256_mul_ps(vs,_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw))),vm);
                            const auto* v=x+b*256+group*32+g*8;
                            s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0); s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                            s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2); s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                        }
                    }
                }
            }
        }
        y[r]=sum8(s0);y[rows+r]=sum8(s1);y[2*rows+r]=sum8(s2);y[3*rows+r]=sum8(s3);
    }
    return true;
}
template<bool affine>
__attribute__((target("avx2,fma")))
bool gemm8_q5_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=affine?24:22;const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%32 || rows>max/8 || cols>max/8 || (cols/32 && rows>max/(cols/32)) || rows*(cols/32)>max/bytes)return false;
    const auto blocks=cols/32;const auto mask=_mm_set1_epi8(15);const auto lanes=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0,s4=s0,s5=s0,s6=s0,s7=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;const auto* high=p+(affine?4:2);
            const std::uint32_t bits=std::uint32_t(high[0])|(std::uint32_t(high[1])<<8)|(std::uint32_t(high[2])<<16)|(std::uint32_t(high[3])<<24);
            const auto bv=_mm256_set1_epi32(static_cast<int>(bits));const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+4));
            const auto lo=_mm_and_si128(raw,mask),hi=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
            const auto scale=_mm256_set1_ps(fp16_to_fp32(p)),offset=_mm256_set1_ps(affine?fp16_to_fp32(p+2):0);
            for(int g=0;g<4;++g){
                auto bytes8=g<2?lo:hi;if(g%2)bytes8=_mm_srli_si128(bytes8,8);
                auto q=_mm256_cvtepu8_epi32(bytes8);const auto shift=_mm256_add_epi32(lanes,_mm256_set1_epi32(g*8));
                q=_mm256_or_si256(q,_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bv,shift),_mm256_set1_epi32(1)),4));
                if constexpr(!affine)q=_mm256_sub_epi32(q,_mm256_set1_epi32(16));
                const auto w=_mm256_add_ps(_mm256_mul_ps(scale,_mm256_cvtepi32_ps(q)),offset);const auto* v=x+b*32+g*8;
                s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0);s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2);s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                s4=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+4*cols),s4);s5=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+5*cols),s5);
                s6=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+6*cols),s6);s7=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+7*cols),s7);
            }
        }
        y[r]=sum8(s0);y[rows+r]=sum8(s1);y[2*rows+r]=sum8(s2);y[3*rows+r]=sum8(s3);
        y[4*rows+r]=sum8(s4);y[5*rows+r]=sum8(s5);y[6*rows+r]=sum8(s6);y[7*rows+r]=sum8(s7);
    }
    return true;
}
// Eight-token register tile. Each decoded eight-weight vector is reused for
// eight independent FP32 activations before advancing to the next group.
template<bool kquant>
__attribute__((target("avx2,fma")))
bool gemm8_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t block=kquant?256:32,bytes=kquant?144:18;
    const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%block || rows>max/8 || cols>max/8 ||
       (cols/block && rows>max/(cols/block)) || rows*(cols/block)>max/bytes) return false;
    const auto blocks=cols/block; const __m128i mask=_mm_set1_epi8(15);
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0,s4=s0,s5=s0,s6=s0,s7=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            if constexpr(!kquant) {
                const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
                const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
                const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
                const auto scale=_mm256_set1_ps(fp16_to_fp32(p));
                for(int g=0;g<4;++g) {
                    auto bytes8=g<2?lo:hi; if(g%2)bytes8=_mm_srli_si128(bytes8,8);
                    const auto w=_mm256_mul_ps(scale,_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes8)));
                    const auto* v=x+b*32+g*8;
                    s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0);
                    s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                    s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2);
                    s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                    s4=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+4*cols),s4);s5=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+5*cols),s5);
                    s6=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+6*cols),s6);s7=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+7*cols),s7);
                }
            } else {
                const auto* sc=p+4;const auto* qs=p+16;const float d=fp16_to_fp32(p),dm=fp16_to_fp32(p+2);
                for(std::size_t group=0;group<8;++group) {
                    const int scale=group<4?sc[group]&63:(sc[group+4]&15)|((sc[group-4]>>6)<<4);
                    const int minimum=group<4?sc[group+4]&63:(sc[group+4]>>4)|((sc[group]>>6)<<4);
                    const auto vs=_mm256_set1_ps(d*scale),vm=_mm256_set1_ps(dm*minimum);
                    const auto* packed=qs+(group/2)*32;
                    for(int g=0;g<4;++g) {
                        auto raw=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed+g*8));
                        if(group%2)raw=_mm_srli_epi16(raw,4);
                        raw=_mm_and_si128(raw,mask);
                        const auto w=_mm256_sub_ps(_mm256_mul_ps(vs,_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw))),vm);
                        const auto* v=x+b*256+group*32+g*8;
                        s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0); s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                        s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2); s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                        s4=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+4*cols),s4);s5=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+5*cols),s5);
                        s6=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+6*cols),s6);s7=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+7*cols),s7);
                    }
                }
            }
        }
        y[r]=sum8(s0);y[rows+r]=sum8(s1);y[2*rows+r]=sum8(s2);y[3*rows+r]=sum8(s3);
        y[4*rows+r]=sum8(s4);y[5*rows+r]=sum8(s5);y[6*rows+r]=sum8(s6);y[7*rows+r]=sum8(s7);
    }
    return true;
}
template<bool affine>
__attribute__((target("avx2,fma,f16c")))
bool gemm8_q5_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=affine?24:22;const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%32 || rows>max/8 || cols>max/8 || (cols/32 && rows>max/(cols/32)) || rows*(cols/32)>max/bytes)return false;
    const auto blocks=cols/32;const auto mask=_mm_set1_epi8(15);const auto lanes=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0,s4=s0,s5=s0,s6=s0,s7=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;const auto* high=p+(affine?4:2);
            const std::uint32_t bits=std::uint32_t(high[0])|(std::uint32_t(high[1])<<8)|(std::uint32_t(high[2])<<16)|(std::uint32_t(high[3])<<24);
            const auto bv=_mm256_set1_epi32(static_cast<int>(bits));const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+4));
            const auto lo=_mm_and_si128(raw,mask),hi=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
            const auto scale=_mm256_set1_ps(fp16_to_fp32_f16c(p)),offset=_mm256_set1_ps(affine?fp16_to_fp32_f16c(p+2):0);
            for(int g=0;g<4;++g){
                auto bytes8=g<2?lo:hi;if(g%2)bytes8=_mm_srli_si128(bytes8,8);
                auto q=_mm256_cvtepu8_epi32(bytes8);const auto shift=_mm256_add_epi32(lanes,_mm256_set1_epi32(g*8));
                q=_mm256_or_si256(q,_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bv,shift),_mm256_set1_epi32(1)),4));
                if constexpr(!affine)q=_mm256_sub_epi32(q,_mm256_set1_epi32(16));
                const auto w=_mm256_add_ps(_mm256_mul_ps(scale,_mm256_cvtepi32_ps(q)),offset);const auto* v=x+b*32+g*8;
                s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0);s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2);s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                s4=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+4*cols),s4);s5=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+5*cols),s5);
                s6=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+6*cols),s6);s7=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+7*cols),s7);
            }
        }
        y[r]=sum8(s0);y[rows+r]=sum8(s1);y[2*rows+r]=sum8(s2);y[3*rows+r]=sum8(s3);
        y[4*rows+r]=sum8(s4);y[5*rows+r]=sum8(s5);y[6*rows+r]=sum8(s6);y[7*rows+r]=sum8(s7);
    }
    return true;
}
template<bool kquant>
__attribute__((target("avx2,fma,f16c")))
bool gemm8_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t block=kquant?256:32,bytes=kquant?144:18;
    const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%block || rows>max/8 || cols>max/8 ||
       (cols/block && rows>max/(cols/block)) || rows*(cols/block)>max/bytes) return false;
    const auto blocks=cols/block; const __m128i mask=_mm_set1_epi8(15);
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0,s4=s0,s5=s0,s6=s0,s7=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            if constexpr(!kquant) {
                const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
                const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
                const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
                const auto scale=_mm256_set1_ps(fp16_to_fp32_f16c(p));
                for(int g=0;g<4;++g) {
                    auto bytes8=g<2?lo:hi; if(g%2)bytes8=_mm_srli_si128(bytes8,8);
                    const auto w=_mm256_mul_ps(scale,_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes8)));
                    const auto* v=x+b*32+g*8;
                    s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0);
                    s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                    s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2);
                    s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                    s4=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+4*cols),s4);s5=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+5*cols),s5);
                    s6=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+6*cols),s6);s7=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+7*cols),s7);
                }
            } else {
                const auto* sc=p+4;const auto* qs=p+16;const float d=fp16_to_fp32_f16c(p),dm=fp16_to_fp32_f16c(p+2);
                for(std::size_t group=0;group<8;++group) {
                    const int scale=group<4?sc[group]&63:(sc[group+4]&15)|((sc[group-4]>>6)<<4);
                    const int minimum=group<4?sc[group+4]&63:(sc[group+4]>>4)|((sc[group]>>6)<<4);
                    const auto vs=_mm256_set1_ps(d*scale),vm=_mm256_set1_ps(dm*minimum);
                    const auto* packed=qs+(group/2)*32;
                    for(int g=0;g<4;++g) {
                        auto raw=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed+g*8));
                        if(group%2)raw=_mm_srli_epi16(raw,4);
                        raw=_mm_and_si128(raw,mask);
                        const auto w=_mm256_sub_ps(_mm256_mul_ps(vs,_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw))),vm);
                        const auto* v=x+b*256+group*32+g*8;
                        s0=_mm256_fmadd_ps(w,_mm256_loadu_ps(v),s0); s1=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+cols),s1);
                        s2=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+2*cols),s2); s3=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+3*cols),s3);
                        s4=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+4*cols),s4);s5=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+5*cols),s5);
                        s6=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+6*cols),s6);s7=_mm256_fmadd_ps(w,_mm256_loadu_ps(v+7*cols),s7);
                    }
                }
            }
        }
        y[r]=sum8(s0);y[rows+r]=sum8(s1);y[2*rows+r]=sum8(s2);y[3*rows+r]=sum8(s3);
        y[4*rows+r]=sum8(s4);y[5*rows+r]=sum8(s5);y[6*rows+r]=sum8(s6);y[7*rows+r]=sum8(s7);
    }
    return true;
}
template<bool affine>
__attribute__((target("avx2,fma,f16c")))
bool gemv_q5_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=affine?24:22;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const auto blocks=cols/32;
    const auto mask=_mm_set1_epi8(15); const auto lanes=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for(std::size_t r=0;r<rows;++r) {
        __m256 sums[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes; const auto* high=p+(affine?4:2);
            const std::uint32_t bits=std::uint32_t(high[0])|(std::uint32_t(high[1])<<8)|(std::uint32_t(high[2])<<16)|(std::uint32_t(high[3])<<24);
            const auto bitsvec=_mm256_set1_epi32(static_cast<int>(bits));
            const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+4));
            const auto low=_mm_and_si128(raw,mask), upper=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
            const auto scale=_mm256_set1_ps(fp16_to_fp32_f16c(p));
            const auto offset=_mm256_set1_ps(affine?fp16_to_fp32_f16c(p+2):0);
            for(int g=0;g<4;++g) {
                auto bytes16=g<2?low:upper;
                if(g%2) bytes16=_mm_srli_si128(bytes16,8);
                auto q=_mm256_cvtepu8_epi32(bytes16);
                const auto shift=_mm256_add_epi32(lanes,_mm256_set1_epi32(g*8));
                const auto hi=_mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(bitsvec,shift),_mm256_set1_epi32(1)),4);
                q=_mm256_or_si256(q,hi);
                if constexpr(!affine) q=_mm256_sub_epi32(q,_mm256_set1_epi32(16));
                const auto v=_mm256_add_ps(_mm256_mul_ps(scale,_mm256_cvtepi32_ps(q)),offset);
                sums[g]=_mm256_fmadd_ps(v,_mm256_loadu_ps(x+b*32+g*8),sums[g]);
            }
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(sums[0],sums[1]),_mm256_add_ps(sums[2],sums[3])));
    }
    return true;
}

__attribute__((target("avx2,fma,f16c")))
bool gemv2_q4_k_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=144;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) ||
       rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes || rows>std::numeric_limits<std::size_t>::max()/2 || cols>std::numeric_limits<std::size_t>::max()/2) return false;
    const auto blocks=cols/256; const __m128i mask=_mm_set1_epi8(15);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0,t0=s0,t1=s0,t2=s0,t3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes; const auto* sc=p+4; const auto* qs=p+16;
            const float d=fp16_to_fp32_f16c(p), dmin=fp16_to_fp32_f16c(p+2);
            // Consecutive groups share the same packed bytes. Preserve
            // each accumulation chain's original group ordering.
            for(std::size_t pair=0;pair<4;++pair) {
                const auto* packed=qs+pair*32;
                const auto raw0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
                const auto raw1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed+16));
                for(std::size_t side=0;side<2;++side) {
                    const auto group=pair*2+side;
                    const int scale=group<4 ? sc[group]&63 : (sc[group+4]&15)|((sc[group-4]>>6)<<4);
                    const int minimum=group<4 ? sc[group+4]&63 : (sc[group+4]>>4)|((sc[group]>>6)<<4);
                    const auto vs=_mm256_set1_ps(d*scale), vm=_mm256_set1_ps(dmin*minimum);
                    auto a0=side?_mm_srli_epi16(raw0,4):raw0;
                    auto a1=side?_mm_srli_epi16(raw1,4):raw1;
                    a0=_mm_and_si128(a0,mask);a1=_mm_and_si128(a1,mask);
                    const auto q0=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a0));
                    const auto q1=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a0,8)));
                    const auto q2=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a1));
                    const auto q3=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a1,8)));
                    const auto* v=x+b*256+group*32;
                    const auto w0=_mm256_sub_ps(_mm256_mul_ps(vs,q0),vm);
                    const auto w1=_mm256_sub_ps(_mm256_mul_ps(vs,q1),vm);
                    const auto w2=_mm256_sub_ps(_mm256_mul_ps(vs,q2),vm);
                    const auto w3=_mm256_sub_ps(_mm256_mul_ps(vs,q3),vm);
                    const auto* z=v+cols;
                    s0=_mm256_fmadd_ps(w0,_mm256_loadu_ps(v),s0); s1=_mm256_fmadd_ps(w1,_mm256_loadu_ps(v+8),s1);
                    s2=_mm256_fmadd_ps(w2,_mm256_loadu_ps(v+16),s2); s3=_mm256_fmadd_ps(w3,_mm256_loadu_ps(v+24),s3);
                    t0=_mm256_fmadd_ps(w0,_mm256_loadu_ps(z),t0); t1=_mm256_fmadd_ps(w1,_mm256_loadu_ps(z+8),t1);
                    t2=_mm256_fmadd_ps(w2,_mm256_loadu_ps(z+16),t2); t3=_mm256_fmadd_ps(w3,_mm256_loadu_ps(z+24),t3);
                }
            }
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
        y[rows+r]=sum8(_mm256_add_ps(_mm256_add_ps(t0,t1),_mm256_add_ps(t2,t3)));
    }
    return true;
}
__attribute__((target("avx2,fma,f16c")))
bool gemv_q4_k_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=144;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) ||
       rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const auto blocks=cols/256; const __m128i mask=_mm_set1_epi8(15);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes; const auto* sc=p+4; const auto* qs=p+16;
            const float d=fp16_to_fp32_f16c(p), dmin=fp16_to_fp32_f16c(p+2);
            // Consecutive groups share the same packed bytes. Preserve
            // each accumulation chain's original group ordering.
            for(std::size_t pair=0;pair<4;++pair) {
                const auto* packed=qs+pair*32;
                const auto raw0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
                const auto raw1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed+16));
                for(std::size_t side=0;side<2;++side) {
                    const auto group=pair*2+side;
                    const int scale=group<4 ? sc[group]&63 : (sc[group+4]&15)|((sc[group-4]>>6)<<4);
                    const int minimum=group<4 ? sc[group+4]&63 : (sc[group+4]>>4)|((sc[group]>>6)<<4);
                    const auto vs=_mm256_set1_ps(d*scale), vm=_mm256_set1_ps(dmin*minimum);
                    auto a0=side?_mm_srli_epi16(raw0,4):raw0;
                    auto a1=side?_mm_srli_epi16(raw1,4):raw1;
                    a0=_mm_and_si128(a0,mask);a1=_mm_and_si128(a1,mask);
                    const auto q0=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a0));
                    const auto q1=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a0,8)));
                    const auto q2=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(a1));
                    const auto q3=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(a1,8)));
                    const auto* v=x+b*256+group*32;
                    s0=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vs,q0),vm),_mm256_loadu_ps(v),s0);
                    s1=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vs,q1),vm),_mm256_loadu_ps(v+8),s1);
                    s2=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vs,q2),vm),_mm256_loadu_ps(v+16),s2);
                    s3=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(vs,q3),vm),_mm256_loadu_ps(v+24),s3);
                }
            }
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
    }
    return true;
}

__attribute__((target("avx2,fma,f16c")))
bool gemv_iq4_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=18;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    const __m128i mask=_mm_set1_epi8(15);
    const auto blocks=cols/32;
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
            const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
            const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
            const auto v0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            const auto v1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8)));
            const auto v2=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            const auto v3=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8)));
            const auto scale=_mm256_set1_ps(fp16_to_fp32_f16c(p)); const auto* v=x+b*32;
            s0=_mm256_fmadd_ps(_mm256_mul_ps(v0,scale),_mm256_loadu_ps(v),s0);
            s1=_mm256_fmadd_ps(_mm256_mul_ps(v1,scale),_mm256_loadu_ps(v+8),s1);
            s2=_mm256_fmadd_ps(_mm256_mul_ps(v2,scale),_mm256_loadu_ps(v+16),s2);
            s3=_mm256_fmadd_ps(_mm256_mul_ps(v3,scale),_mm256_loadu_ps(v+24),s3);
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
    }
    return true;
}

// Input activations exclude -128: the adjacent-pair dot cannot saturate i16.
__attribute__((target("avx2,fma"),always_inline))
inline __m256i dot_q8_lanes(__m256i weights,const std::int8_t* input) {
    const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(input));
    const auto pairs=_mm256_maddubs_epi16(_mm256_abs_epi8(weights),_mm256_sign_epi8(v,weights));
    return _mm256_madd_epi16(pairs,_mm256_set1_epi16(1));
}
template<int N,bool CacheK>
__attribute__((target("avx2,fma")))
void gemm_q8_avx_tile(std::uint32_t type,const std::uint8_t* weights,const Q8ActivationBlock* x,float* y,
                  std::size_t rows,std::size_t cols) {
    const auto xb=cols/32;const auto rowbytes=type==12?(cols/256)*144:xb*(type==20?18:type==6?22:type==7?24:34);
    const auto mask=_mm_set1_epi8(15);
    const auto lut=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    for(std::size_t r=0;r<rows;++r) {
        __m256 sums[N];float offsets[N]={};
        for(int t=0;t<N;++t)sums[t]=_mm256_setzero_ps();
        const auto* row=weights+r*rowbytes;float cached_d=0,cached_m=0;
        for(std::size_t b=0;b<xb;++b) {
            __m256i w;float scale,offset=0;
            if(type==20) {
                const auto* p=row+b*18;const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
                const auto lo=_mm_shuffle_epi8(lut,_mm_and_si128(raw,mask));
                const auto hi=_mm_shuffle_epi8(lut,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
                w=_mm256_set_m128i(hi,lo);scale=fp16_to_fp32(p);
            } else if(type==6 || type==7) {
                const auto* p=row+b*(type==6?22:24);const auto* high=p+(type==7?4:2);const auto* low=high+4;
                std::uint32_t bits;std::memcpy(&bits,high,4);
                const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low));
                auto nibbles=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw,4),mask),_mm_and_si128(raw,mask));
                const auto broadcast=_mm256_set1_epi32(static_cast<int>(bits));
                const auto byteindex=_mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
                const auto bitmask=_mm256_setr_epi8(1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128);
                const auto hibits=_mm256_and_si256(_mm256_shuffle_epi8(broadcast,byteindex),bitmask);
                const auto high16=_mm256_andnot_si256(_mm256_cmpeq_epi8(hibits,_mm256_setzero_si256()),_mm256_set1_epi8(16));
                w=_mm256_or_si256(nibbles,high16);if(type==6)w=_mm256_sub_epi8(w,_mm256_set1_epi8(16));
                scale=fp16_to_fp32(p);offset=type==7?fp16_to_fp32(p+2):0;
            } else if(type==8) {
                const auto* p=row+b*34;w=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+2));scale=fp16_to_fp32(p);
            } else {
                const auto* p=row+(b/8)*144;const auto* sc=p+4;const auto g=b%8;
                const int sca=g<4?sc[g]&63:(sc[g+4]&15)|((sc[g-4]>>6)<<4);
                const int min=g<4?sc[g+4]&63:(sc[g+4]>>4)|((sc[g]>>6)<<4);
                if constexpr(CacheK){if(g==0){cached_d=fp16_to_fp32(p);cached_m=fp16_to_fp32(p+2);}scale=cached_d*sca;offset=-cached_m*min;}
                else {scale=fp16_to_fp32(p)*sca;offset=-fp16_to_fp32(p+2)*min;}
                auto lo=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+16+(g/2)*32));
                auto hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+32+(g/2)*32));
                if(g%2){lo=_mm_srli_epi16(lo,4);hi=_mm_srli_epi16(hi,4);}
                w=_mm256_set_m128i(_mm_and_si128(hi,mask),_mm_and_si128(lo,mask));
            }
            for(int t=0;t<N;++t) {const auto& v=x[t*xb+b];
                sums[t]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_q8_lanes(w,v.values)),_mm256_set1_ps(v.scale*scale),sums[t]);
                offsets[t]+=v.scale*offset*float(v.sum);
                if(type==7)offsets[t]+=offset*(v.affine_sum-v.scale*float(v.sum));}
        }
        for(int t=0;t<N;++t)y[t*rows+r]=sum8(sums[t])+offsets[t];
    }
}
template<bool CacheK>
__attribute__((target("avx2,fma")))
void gemm_q8_avx(std::uint32_t type,const std::uint8_t* weights,const Q8ActivationBlock* x,float* y,
                  std::size_t rows,std::size_t cols,std::size_t count) {
    std::size_t t=0;const auto blocks=cols/32;
    for(;count-t>=8;t+=8)gemm_q8_avx_tile<8,CacheK>(type,weights,x+t*blocks,y+t*rows,rows,cols);
    if(count-t>=4){gemm_q8_avx_tile<4,CacheK>(type,weights,x+t*blocks,y+t*rows,rows,cols);t+=4;}
    if(count-t>=2){gemm_q8_avx_tile<2,CacheK>(type,weights,x+t*blocks,y+t*rows,rows,cols);t+=2;}
    if(count-t)gemm_q8_avx_tile<1,CacheK>(type,weights,x+t*blocks,y+t*rows,rows,cols);
}
__attribute__((target("avx2,fma,f16c")))
bool gemv2_iq4_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=18;
    if(cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
       rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes || rows>std::numeric_limits<std::size_t>::max()/2 || cols>std::numeric_limits<std::size_t>::max()/2) return false;
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113),mask=_mm_set1_epi8(15);
    const auto blocks=cols/32;
    for(std::size_t r=0;r<rows;++r) {
        __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0,b0=a0,b1=a0,b2=a0,b3=a0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const auto raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
            const auto lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
            const auto hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
            const auto scale=_mm256_set1_ps(fp16_to_fp32_f16c(p));
            const auto v0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),scale);
            const auto v1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8))),scale);
            const auto v2=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),scale);
            const auto v3=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8))),scale);
            const auto* p0=x+b*32; const auto* p1=p0+cols;
            a0=_mm256_fmadd_ps(v0,_mm256_loadu_ps(p0),a0); a1=_mm256_fmadd_ps(v1,_mm256_loadu_ps(p0+8),a1);
            a2=_mm256_fmadd_ps(v2,_mm256_loadu_ps(p0+16),a2); a3=_mm256_fmadd_ps(v3,_mm256_loadu_ps(p0+24),a3);
            b0=_mm256_fmadd_ps(v0,_mm256_loadu_ps(p1),b0); b1=_mm256_fmadd_ps(v1,_mm256_loadu_ps(p1+8),b1);
            b2=_mm256_fmadd_ps(v2,_mm256_loadu_ps(p1+16),b2); b3=_mm256_fmadd_ps(v3,_mm256_loadu_ps(p1+24),b3);
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
        y[rows+r]=sum8(_mm256_add_ps(_mm256_add_ps(b0,b1),_mm256_add_ps(b2,b3)));
    }
    return true;
}

template<bool q4>
__attribute__((target("avx2,fma,f16c")))
bool gemv_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=q4?18:34;
    if (cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
        rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const auto blocks=cols/32;
    const __m128i mask=_mm_set1_epi8(15);
    const __m256i zero=_mm256_set1_epi32(8);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const __m256 scale=_mm256_set1_ps(fp16_to_fp32_f16c(p));
            __m256 v0,v1,v2,v3;
            if constexpr(q4) {
                const __m128i raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
                const __m128i lo=_mm_and_si128(raw,mask);
                const __m128i hi=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
                v0=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo),zero));
                v1=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo,8)),zero));
                v2=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi),zero));
                v3=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi,8)),zero));
            } else {
                const auto* q=p+2;
                v0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q))));
                v1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q+8))));
                v2=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q+16))));
                v3=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q+24))));
            }
            const float* v=x+b*32;
            __m256 b0=_mm256_mul_ps(v0,_mm256_loadu_ps(v));
            __m256 b1=_mm256_mul_ps(v1,_mm256_loadu_ps(v+8));
            b0=_mm256_fmadd_ps(v2,_mm256_loadu_ps(v+16),b0);
            b1=_mm256_fmadd_ps(v3,_mm256_loadu_ps(v+24),b1);
            s0=_mm256_fmadd_ps(b0,scale,s0);
            s1=_mm256_fmadd_ps(b1,scale,s1);
        }
        y[r]=sum8(_mm256_add_ps(s0,s1));
    }
    return true;
}

__attribute__((target("avx2,fma")))
static bool gemv_iq4_xs_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=136,block=256;const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%block || (cols/block && rows>max/(cols/block)) || rows*(cols/block)>max/bytes)return false;
    const auto blocks=cols/block;
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    const __m128i mask=_mm_set1_epi8(15);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const float d=fp16_to_fp32(p);
            const unsigned high=unsigned(p[2])|(unsigned(p[3])<<8);
            for(std::size_t g=0;g<8;++g) {
                const unsigned ls=((p[4+g/2]>>(4*(g%2)))&15)|(((high>>(2*g))&3)<<4);
                const __m256 scale=_mm256_set1_ps(d*(int(ls)-32));
                const __m128i raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+8+g*16));
                const __m128i lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
                const __m128i hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
                const float* v=x+b*256+g*32;
                __m256 b0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),_mm256_loadu_ps(v));
                __m256 b1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8))),_mm256_loadu_ps(v+8));
                b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),_mm256_loadu_ps(v+16),b0);
                b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8))),_mm256_loadu_ps(v+24),b1);
                s0=_mm256_fmadd_ps(b0,scale,s0);
                s1=_mm256_fmadd_ps(b1,scale,s1);
            }
        }
        y[r]=sum8(_mm256_add_ps(s0,s1));
    }
    return true;
}

__attribute__((target("avx2,fma,f16c")))
static bool gemv_iq4_xs_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=136,block=256;const auto max=std::numeric_limits<std::size_t>::max();
    if(cols%block || (cols/block && rows>max/(cols/block)) || rows*(cols/block)>max/bytes)return false;
    const auto blocks=cols/block;
    const __m128i table=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    const __m128i mask=_mm_set1_epi8(15);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const float d=fp16_to_fp32_f16c(p);
            const unsigned high=unsigned(p[2])|(unsigned(p[3])<<8);
            for(std::size_t g=0;g<8;++g) {
                const unsigned ls=((p[4+g/2]>>(4*(g%2)))&15)|(((high>>(2*g))&3)<<4);
                const __m256 scale=_mm256_set1_ps(d*(int(ls)-32));
                const __m128i raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+8+g*16));
                const __m128i lo=_mm_shuffle_epi8(table,_mm_and_si128(raw,mask));
                const __m128i hi=_mm_shuffle_epi8(table,_mm_and_si128(_mm_srli_epi16(raw,4),mask));
                const float* v=x+b*256+g*32;
                __m256 b0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),_mm256_loadu_ps(v));
                __m256 b1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo,8))),_mm256_loadu_ps(v+8));
                b0=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),_mm256_loadu_ps(v+16),b0);
                b1=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi,8))),_mm256_loadu_ps(v+24),b1);
                s0=_mm256_fmadd_ps(b0,scale,s0);
                s1=_mm256_fmadd_ps(b1,scale,s1);
            }
        }
        y[r]=sum8(_mm256_add_ps(s0,s1));
    }
    return true;
}

__attribute__((target("avx2,fma")))
static bool gemv_q3_k_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=110;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) ||
       rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const auto blocks=cols/256;
    const __m128i mask3=_mm_set1_epi8(3), zero128=_mm_setzero_si128();
    const __m256i four=_mm256_set1_epi32(4);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const auto* masks=p; const auto* qs=p+32; const auto* scales=p+96;
            const float d=fp16_to_fp32(p+108);
            const __m128i hm_lo=_mm_loadu_si128(reinterpret_cast<const __m128i*>(masks));
            const __m128i hm_hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(masks+16));
            for(std::size_t half_index=0;half_index<2;++half_index) {
                const __m128i q_lo=_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs+half_index*32));
                const __m128i q_hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs+half_index*32+16));
                for(std::size_t chunk=0;chunk<4;++chunk) {
                    const __m128i ql=_mm_and_si128(_mm_srli_epi16(q_lo,int(2*chunk)),mask3);
                    const __m128i qh=_mm_and_si128(_mm_srli_epi16(q_hi,int(2*chunk)),mask3);
                    const __m128i bit=_mm_set1_epi8(static_cast<char>(1u<<(half_index*4+chunk)));
                    const __m128i sub_lo=_mm_cmpeq_epi8(_mm_and_si128(hm_lo,bit),zero128);
                    const __m128i sub_hi=_mm_cmpeq_epi8(_mm_and_si128(hm_hi,bit),zero128);
                    for(std::size_t side=0;side<2;++side) {
                        const std::size_t group=half_index*8+chunk*2+side;
                        const unsigned lo=(scales[group%8]>>(group<8?0:4))&15;
                        const unsigned hi=(scales[8+group%4]>>(2*(group/4)))&3;
                        const __m256 scale=_mm256_set1_ps(d*(int(lo|(hi<<4))-32));
                        const __m128i qb=side?qh:ql;
                        const __m128i sb=side?sub_hi:sub_lo;
                        const __m256i i0=_mm256_sub_epi32(_mm256_cvtepu8_epi32(qb),_mm256_and_si256(_mm256_cvtepi8_epi32(sb),four));
                        const __m256i i1=_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(qb,8)),_mm256_and_si256(_mm256_cvtepi8_epi32(_mm_srli_si128(sb,8)),four));
                        const float* v=x+b*256+group*16;
                        s0=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i0),scale),_mm256_loadu_ps(v),s0);
                        s1=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i1),scale),_mm256_loadu_ps(v+8),s1);
                    }
                }
            }
        }
        y[r]=sum8(_mm256_add_ps(s0,s1));
    }
    return true;
}

__attribute__((target("avx2,fma,f16c")))
static bool gemv_q3_k_avx_f16c(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=110;
    if(cols%256 || (cols/256 && rows>std::numeric_limits<std::size_t>::max()/(cols/256)) ||
       rows*(cols/256)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const auto blocks=cols/256;
    const __m128i mask3=_mm_set1_epi8(3), zero128=_mm_setzero_si128();
    const __m256i four=_mm256_set1_epi32(4);
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const auto* masks=p; const auto* qs=p+32; const auto* scales=p+96;
            const float d=fp16_to_fp32_f16c(p+108);
            const __m128i hm_lo=_mm_loadu_si128(reinterpret_cast<const __m128i*>(masks));
            const __m128i hm_hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(masks+16));
            for(std::size_t half_index=0;half_index<2;++half_index) {
                const __m128i q_lo=_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs+half_index*32));
                const __m128i q_hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs+half_index*32+16));
                for(std::size_t chunk=0;chunk<4;++chunk) {
                    const __m128i ql=_mm_and_si128(_mm_srli_epi16(q_lo,int(2*chunk)),mask3);
                    const __m128i qh=_mm_and_si128(_mm_srli_epi16(q_hi,int(2*chunk)),mask3);
                    const __m128i bit=_mm_set1_epi8(static_cast<char>(1u<<(half_index*4+chunk)));
                    const __m128i sub_lo=_mm_cmpeq_epi8(_mm_and_si128(hm_lo,bit),zero128);
                    const __m128i sub_hi=_mm_cmpeq_epi8(_mm_and_si128(hm_hi,bit),zero128);
                    for(std::size_t side=0;side<2;++side) {
                        const std::size_t group=half_index*8+chunk*2+side;
                        const unsigned lo=(scales[group%8]>>(group<8?0:4))&15;
                        const unsigned hi=(scales[8+group%4]>>(2*(group/4)))&3;
                        const __m256 scale=_mm256_set1_ps(d*(int(lo|(hi<<4))-32));
                        const __m128i qb=side?qh:ql;
                        const __m128i sb=side?sub_hi:sub_lo;
                        const __m256i i0=_mm256_sub_epi32(_mm256_cvtepu8_epi32(qb),_mm256_and_si256(_mm256_cvtepi8_epi32(sb),four));
                        const __m256i i1=_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(qb,8)),_mm256_and_si256(_mm256_cvtepi8_epi32(_mm_srli_si128(sb,8)),four));
                        const float* v=x+b*256+group*16;
                        s0=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i0),scale),_mm256_loadu_ps(v),s0);
                        s1=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(i1),scale),_mm256_loadu_ps(v+8),s1);
                    }
                }
            }
        }
        y[r]=sum8(_mm256_add_ps(s0,s1));
    }
    return true;
}

template<bool q4>
__attribute__((target("avx2,fma")))
bool gemv_avx(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    constexpr std::size_t bytes=q4?18:34;
    if (cols%32 || (cols/32 && rows>std::numeric_limits<std::size_t>::max()/(cols/32)) ||
        rows*(cols/32)>std::numeric_limits<std::size_t>::max()/bytes) return false;
    const auto blocks=cols/32;
    for(std::size_t r=0;r<rows;++r) {
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(std::size_t b=0;b<blocks;++b) {
            const auto* p=a+(r*blocks+b)*bytes;
            const __m256 scale=_mm256_set1_ps(fp16_to_fp32(p));
            __m256 v0,v1,v2,v3;
            if constexpr(q4) {
                const __m128i raw=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+2));
                const __m128i mask=_mm_set1_epi8(15);
                const __m128i lo=_mm_and_si128(raw,mask);
                const __m128i hi=_mm_and_si128(_mm_srli_epi16(raw,4),mask);
                const __m256i zero=_mm256_set1_epi32(8);
                v0=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo),zero));
                v1=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo,8)),zero));
                v2=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi),zero));
                v3=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi,8)),zero));
            } else {
                const auto* q=p+2;
                v0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q))));
                v1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q+8))));
                v2=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q+16))));
                v3=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q+24))));
            }
            const float* v=x+b*32;
            s0=_mm256_fmadd_ps(_mm256_mul_ps(v0,scale),_mm256_loadu_ps(v),s0);
            s1=_mm256_fmadd_ps(_mm256_mul_ps(v1,scale),_mm256_loadu_ps(v+8),s1);
            s2=_mm256_fmadd_ps(_mm256_mul_ps(v2,scale),_mm256_loadu_ps(v+16),s2);
            s3=_mm256_fmadd_ps(_mm256_mul_ps(v3,scale),_mm256_loadu_ps(v+24),s3);
        }
        y[r]=sum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
    }
    return true;
}

}
#endif
#ifdef ENGINE_QUANT_X86
// Q6_K unpack to signed bytes and accumulate Q8_K in exact integer lanes.
__attribute__((target("avx2")))
static void q6_k_q8_avx(const std::uint8_t* weights,const Q8ActivationBlock* x,float* y,std::size_t rows,std::size_t cols,std::size_t count){
    const auto blocks=cols/256;const auto mask4=_mm256_set1_epi8(15),mask2=_mm256_set1_epi8(3),minus32=_mm256_set1_epi8(32);
    for(std::size_t r=0;r<rows;++r)for(std::size_t t=0;t<count;++t){float sums[8]={};for(std::size_t b=0;b<blocks;++b){const auto* p=weights+(r*blocks+b)*210;auto acc=_mm256_setzero_si256();
        for(int half=0;half<2;++half){auto hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+128+half*32));for(int part=0;part<4;++part){auto raw=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+half*64+(part%2)*32));auto lo=part<2?_mm256_and_si256(raw,mask4):_mm256_and_si256(_mm256_srli_epi16(raw,4),mask4);auto hb=_mm256_and_si256(_mm256_srli_epi16(hi,2*part),mask2);auto q=_mm256_sub_epi8(_mm256_or_si256(lo,_mm256_slli_epi16(hb,4)),minus32);const auto& act=x[t*(cols/32)+b*8+half*4+part];auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(act.values));
            for(int side=0;side<2;++side){auto qq=side?_mm256_extracti128_si256(q,1):_mm256_castsi256_si128(q);auto aa=side?_mm256_extracti128_si256(a,1):_mm256_castsi256_si128(a);auto prod=_mm256_mullo_epi16(_mm256_cvtepi8_epi16(qq),_mm256_cvtepi8_epi16(aa));auto pair=_mm_add_epi16(_mm256_castsi256_si128(prod),_mm256_extracti128_si256(prod,1));const auto rawscale=p[192+half*8+part*2+side];const int scale=rawscale<128?int(rawscale):int(rawscale)-256;acc=_mm256_add_epi32(acc,_mm256_mullo_epi32(_mm256_cvtepi16_epi32(pair),_mm256_set1_epi32(scale)));}
        }}alignas(32) int lanes[8];_mm256_store_si256(reinterpret_cast<__m256i*>(lanes),acc);const auto scale=fp16_to_fp32(p+208)*x[t*(cols/32)+b*8].scale;for(int j=0;j<8;++j)sums[j]+=scale*float(lanes[j]);}
        float sum=0;for(auto v:sums)sum+=v;y[t*rows+r]=sum;
    }
}
// PTQ radix-3 groups expanded in SIMD, with exact integer Q8 dot products.
__attribute__((target("avx2")))
static __m128i ptq_digits(__m128i bytes,int power){
    const auto mask=_mm_set1_epi16(255),p=_mm_set1_epi16(short(power));
    auto lo=_mm_and_si128(_mm_mullo_epi16(_mm_and_si128(bytes,mask),p),mask);
    auto hi=_mm_slli_epi16(_mm_mullo_epi16(_mm_srli_epi16(bytes,8),p),8);
    auto v=_mm_xor_si128(_mm_or_si128(lo,hi),_mm_set1_epi8(char(0x80)));
    auto a=_mm_cmpgt_epi8(v,_mm_set1_epi8(char(85^128))),b=_mm_cmpgt_epi8(v,_mm_set1_epi8(char(170^128)));
    return _mm_sub_epi8(_mm_sub_epi8(_mm_set1_epi8(-1),a),b);
}
__attribute__((target("avx2")))
static void ptq_q8_avx(const std::uint8_t* weights,const Q8ActivationBlock* x,float* y,std::size_t rows,std::size_t cols,std::size_t count){
    constexpr int powers[]={1,3,9,27,81};const auto blocks=cols/128;
    for(std::size_t r=0;r<rows;++r)for(std::size_t t=0;t<count;++t){float sum=0;for(std::size_t b=0;b<blocks;++b){
        const auto* p=weights+(r*blocks+b)*28;alignas(32) std::int8_t q[128];auto lo=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p));auto hi=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p+16));
        for(int j=0;j<5;++j){_mm_storeu_si128(reinterpret_cast<__m128i*>(q+j*16),ptq_digits(lo,powers[j]));_mm_storel_epi64(reinterpret_cast<__m128i*>(q+80+j*8),ptq_digits(hi,powers[j]));}
        for(int j=0;j<4;++j)for(int k=0;k<2;++k)q[120+j*2+k]=std::int8_t(int((unsigned(std::uint8_t(unsigned(p[24+k])*powers[j]))*3)>>8)-1);
        float partial=0;for(int j=0;j<4;++j){const auto& a=x[t*(cols/32)+b*4+j];auto w=_mm256_load_si256(reinterpret_cast<const __m256i*>(q+j*32));auto av=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.values));
            auto wl=_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w)),wh=_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w,1));
            auto al=_mm256_cvtepi8_epi16(_mm256_castsi256_si128(av)),ah=_mm256_cvtepi8_epi16(_mm256_extracti128_si256(av,1));
            auto sums=_mm256_add_epi32(_mm256_madd_epi16(wl,al),_mm256_madd_epi16(wh,ah));alignas(32) int vals[8];_mm256_store_si256(reinterpret_cast<__m256i*>(vals),sums);int dot=0;for(int v:vals)dot+=v;partial+=a.scale*float(dot);}
        sum+=fp16_to_fp32(p+26)*partial;
    }y[t*rows+r]=sum;}
}
// AVX-512BW+VL+F16C PTQ1_0 x FP32 GEMV: zero stack buffer, zero int->float,
// zero multiplies inside the 128-value block (masked add/sub directly on FP32).
__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
static void gemv_ptq1_0_avx512(const std::uint8_t* weights, const float* input, float* output,
                               std::size_t rows, std::size_t cols) {
    const std::size_t blocks = cols / 128;
    const __m128i thr_pos = _mm_set1_epi8(static_cast<char>(170));
    const __m128i thr_neg = _mm_set1_epi8(static_cast<char>(85));
    for (std::size_t r = 0; r < rows; ++r) {
        __m512 acc_lo = _mm512_setzero_ps();
        __m256 acc_hi = _mm256_setzero_ps();
        const std::uint8_t* row_p = weights + r * blocks * 28;
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::uint8_t* p = row_p + b * 28;
            const float* inp = input + b * 128;
            std::uint16_t h16;
            std::memcpy(&h16, p + 26, 2);
            const float scale = _cvtsh_ss(h16);

            __m512 blk_lo = _mm512_setzero_ps();
            __m256 blk_hi = _mm256_setzero_ps();

            __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            std::uint64_t hi8;
            std::uint16_t tail2;
            std::memcpy(&hi8, p + 16, 8);
            std::memcpy(&tail2, p + 24, 2);
            __m128i hi = _mm_insert_epi16(_mm_cvtsi64_si128(static_cast<std::int64_t>(hi8)), tail2, 4);

            std::uint32_t tail_pos = 0, tail_neg = 0;
            for (int k = 0; k < 5; ++k) {
                const __mmask16 mp_lo = _mm_cmpgt_epu8_mask(lo, thr_pos);
                const __mmask16 mn_lo = _mm_cmple_epu8_mask(lo, thr_neg);
                const __m512 xl = _mm512_loadu_ps(inp + k * 16);
                blk_lo = _mm512_mask_add_ps(blk_lo, mp_lo, blk_lo, xl);
                blk_lo = _mm512_mask_sub_ps(blk_lo, mn_lo, blk_lo, xl);

                const __mmask16 mp_hi = _mm_cmpgt_epu8_mask(hi, thr_pos);
                const __mmask16 mn_hi = _mm_cmple_epu8_mask(hi, thr_neg);
                const __m256 xh = _mm256_loadu_ps(inp + 80 + k * 8);
                blk_hi = _mm256_mask_add_ps(blk_hi, static_cast<__mmask8>(mp_hi), blk_hi, xh);
                blk_hi = _mm256_mask_sub_ps(blk_hi, static_cast<__mmask8>(mn_hi), blk_hi, xh);
                if (k < 4) {
                    tail_pos |= (static_cast<std::uint32_t>(mp_hi >> 8) & 3u) << (2 * k);
                    tail_neg |= (static_cast<std::uint32_t>(mn_hi >> 8) & 3u) << (2 * k);
                }
                if (k < 4) {
                    lo = _mm_add_epi8(_mm_add_epi8(lo, lo), lo);
                    hi = _mm_add_epi8(_mm_add_epi8(hi, hi), hi);
                }
            }
            const __m256 xt = _mm256_loadu_ps(inp + 120);
            blk_hi = _mm256_mask_add_ps(blk_hi, static_cast<__mmask8>(tail_pos), blk_hi, xt);
            blk_hi = _mm256_mask_sub_ps(blk_hi, static_cast<__mmask8>(tail_neg), blk_hi, xt);

            const __m512 vs = _mm512_set1_ps(scale);
            const __m256 vs8 = _mm256_set1_ps(scale);
            acc_lo = _mm512_fmadd_ps(blk_lo, vs, acc_lo);
            acc_hi = _mm256_fmadd_ps(blk_hi, vs8, acc_hi);
        }
        output[r] = _mm512_reduce_add_ps(acc_lo) +
                    _mm512_reduce_add_ps(_mm512_castps256_ps512(acc_hi));
    }
}
// Zen 3 AVX2+FMA+F16C PTQ1_0 x FP32 GEMV: zero stack buffer, 4 independent YMM accumulators
// (separate pos/neg halves across k=0..4 to break the serial add/sub dependency chain on blk),
// 256-bit packed (lo, hi) radix-3 recurrence, and tail folded cleanly at the end of the block.
__attribute__((target("avx2,fma,f16c")))
static void gemv_ptq1_0_avx2(const std::uint8_t* weights, const float* input, float* output,
                             std::size_t rows, std::size_t cols) {
    const std::size_t blocks = cols / 128;
    const __m256i bias = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i tpos = _mm256_set1_epi8(static_cast<char>(170 ^ 0x80));
    const __m256i tneg = _mm256_set1_epi8(static_cast<char>(86 ^ 0x80));
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 acc = _mm256_setzero_ps();
        const std::uint8_t* row_p = weights + r * blocks * 28;
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::uint8_t* p = row_p + b * 28;
            const float* inp = input + b * 128;
            std::uint16_t h16;
            std::memcpy(&h16, p + 26, 2);
            const float scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h16)));

            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            std::uint64_t hi8;
            std::uint16_t tail2;
            std::memcpy(&hi8, p + 16, 8);
            std::memcpy(&tail2, p + 24, 2);
            const __m128i hi = _mm_insert_epi16(_mm_cvtsi64_si128(static_cast<std::int64_t>(hi8)), tail2, 4);
            __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);

            __m256 p0 = _mm256_setzero_ps(), n0 = _mm256_setzero_ps();
            __m256 p1 = _mm256_setzero_ps(), n1 = _mm256_setzero_ps();
            __m256 ph = _mm256_setzero_ps(), nh = _mm256_setzero_ps();
            std::uint64_t tpos_q = 0, tneg_q = 0;
            for (int k = 0; k < 5; ++k) {
                const __m256i vx = _mm256_xor_si256(v, bias);
                const __m256i vp = _mm256_cmpgt_epi8(vx, tpos);
                const __m256i vn = _mm256_cmpgt_epi8(tneg, vx);
                const __m128i lp = _mm256_castsi256_si128(vp);
                const __m128i ln = _mm256_castsi256_si128(vn);
                const __m128i hp = _mm256_extracti128_si256(vp, 1);
                const __m128i hn = _mm256_extracti128_si256(vn, 1);

                const __m256 x0 = _mm256_loadu_ps(inp + k * 16);
                const __m256 x1 = _mm256_loadu_ps(inp + k * 16 + 8);
                const __m256 xh = _mm256_loadu_ps(inp + 80 + k * 8);

                p0 = _mm256_add_ps(p0, _mm256_and_ps(x0, _mm256_castsi256_ps(_mm256_cvtepi8_epi32(lp))));
                n0 = _mm256_add_ps(n0, _mm256_and_ps(x0, _mm256_castsi256_ps(_mm256_cvtepi8_epi32(ln))));
                p1 = _mm256_add_ps(p1, _mm256_and_ps(x1, _mm256_castsi256_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lp, 8)))));
                n1 = _mm256_add_ps(n1, _mm256_and_ps(x1, _mm256_castsi256_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ln, 8)))));
                ph = _mm256_add_ps(ph, _mm256_and_ps(xh, _mm256_castsi256_ps(_mm256_cvtepi8_epi32(hp))));
                nh = _mm256_add_ps(nh, _mm256_and_ps(xh, _mm256_castsi256_ps(_mm256_cvtepi8_epi32(hn))));
                if (k < 4) {
                    tpos_q |= static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hp, 4))) << (16 * k);
                    tneg_q |= static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hn, 4))) << (16 * k);
                    v = _mm256_add_epi8(_mm256_add_epi8(v, v), v);
                }
            }
            const __m256 xt = _mm256_loadu_ps(inp + 120);
            ph = _mm256_add_ps(ph, _mm256_and_ps(xt, _mm256_castsi256_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<std::int64_t>(tpos_q))))));
            nh = _mm256_add_ps(nh, _mm256_and_ps(xt, _mm256_castsi256_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<std::int64_t>(tneg_q))))));
            const __m256 blk = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(p0, p1), ph),
                                             _mm256_add_ps(_mm256_add_ps(n0, n1), nh));
            acc = _mm256_fmadd_ps(blk, _mm256_set1_ps(scale), acc);
        }
        const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        output[r] = _mm_cvtss_f32(s1);
    }
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"), always_inline))
static inline __m256i ptq_to_u_avx512(__m256i v, __m256i thr1, __m256i thr2, __m256i ones) {
    const __mmask32 m1 = _mm256_cmpgt_epu8_mask(v, thr1);
    const __mmask32 m2 = _mm256_cmpgt_epu8_mask(v, thr2);
    const __m256i u1 = _mm256_maskz_mov_epi8(m1, ones);
    return _mm256_mask_add_epi8(u1, m2, u1, ones);
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c"), always_inline))
static inline void ptq_decode_block_avx512(const std::uint8_t* p, __m256i thr1, __m256i thr2, __m256i ones,
                                           __m256i& w0, __m256i& w1, __m256i& w2, __m256i& w3) {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    std::uint64_t hi8;
    std::uint16_t tail2;
    std::memcpy(&hi8, p + 16, 8);
    std::memcpy(&tail2, p + 24, 2);
    const __m128i hi = _mm_insert_epi16(_mm_cvtsi64_si128(static_cast<std::int64_t>(hi8)), tail2, 4);
    const __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    const __m256i v1 = _mm256_add_epi8(_mm256_add_epi8(v0, v0), v0);
    const __m256i v2 = _mm256_add_epi8(_mm256_add_epi8(v1, v1), v1);
    const __m256i v3 = _mm256_add_epi8(_mm256_add_epi8(v2, v2), v2);
    const __m256i v4 = _mm256_add_epi8(_mm256_add_epi8(v3, v3), v3);
    const __m256i u0 = ptq_to_u_avx512(v0, thr1, thr2, ones);
    const __m256i u1 = ptq_to_u_avx512(v1, thr1, thr2, ones);
    const __m256i u2 = ptq_to_u_avx512(v2, thr1, thr2, ones);
    const __m256i u3 = ptq_to_u_avx512(v3, thr1, thr2, ones);
    const __m256i u4 = ptq_to_u_avx512(v4, thr1, thr2, ones);
    const __m128i lu0 = _mm256_castsi256_si128(u0), hu0 = _mm256_extracti128_si256(u0, 1);
    const __m128i lu1 = _mm256_castsi256_si128(u1), hu1 = _mm256_extracti128_si256(u1, 1);
    const __m128i lu2 = _mm256_castsi256_si128(u2), hu2 = _mm256_extracti128_si256(u2, 1);
    const __m128i lu3 = _mm256_castsi256_si128(u3), hu3 = _mm256_extracti128_si256(u3, 1);
    const __m128i lu4 = _mm256_castsi256_si128(u4), hu4 = _mm256_extracti128_si256(u4, 1);
    const std::uint64_t tail8 =
        static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu0, 4))) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu1, 4))) << 16) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu2, 4))) << 32) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu3, 4))) << 48);
    w0 = _mm256_inserti128_si256(_mm256_castsi128_si256(lu0), lu1, 1);
    w1 = _mm256_inserti128_si256(_mm256_castsi128_si256(lu2), lu3, 1);
    w2 = _mm256_inserti128_si256(_mm256_castsi128_si256(lu4), _mm_unpacklo_epi64(hu0, hu1), 1);
    w3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(hu2, hu3)),
                                 _mm_unpacklo_epi64(hu4, _mm_cvtsi64_si128(static_cast<std::int64_t>(tail8))), 1);
}
// Compute exact per-block scaled activation sums ONCE per GEMM call (O(count*cols) instead
// of O(rows*count*cols)), reading values[] directly so stale sum/affine_sum never breaks parity.
static void ptq_fill_scaled_sums(const Q8ActivationBlock* x, std::size_t count, std::size_t xb,
                                 std::size_t blocks, float* dst) {
    for (std::size_t t = 0; t < count; ++t) {
        const Q8ActivationBlock* row = x + t * xb;
        float* out = dst + t * blocks;
        for (std::size_t b = 0; b < blocks; ++b) {
            const Q8ActivationBlock* ax = row + b * 4;
            float s = 0.0f;
            for (std::size_t j = 0; j < 4; ++j) {
                int sum = 0;
                for (int i = 0; i < 32; ++i) sum += ax[j].values[i];
                s += ax[j].scale * static_cast<float>(sum);
            }
            out[b] = s;
        }
    }
}
// AVX-512-VNNI PTQ1_0 x Q8 GEMM: register-only radix-3 unpack -> u8 in {0,1,2},
// exact 128-bit VPDPBUSD per sub-block with NO cross-lane insert/extract/hsum
// inside the b loop, subtracting exact precomputed per-call scaled activation sums.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void ptq_q8_avx512_vnni(const std::uint8_t* weights, const Q8ActivationBlock* x, float* y,
                               std::size_t rows, std::size_t cols, std::size_t count) {
    const std::size_t blocks = cols / 128;
    const std::size_t xb = cols / 32;
    const std::size_t total_sums = count * blocks;
    float stack_sums[1024];
    std::vector<float> heap_sums;
    float* scaled_sums = stack_sums;
    if (total_sums > 1024) { heap_sums.resize(total_sums); scaled_sums = heap_sums.data(); }
    ptq_fill_scaled_sums(x, count, xb, blocks, scaled_sums);
    const __m128i zero = _mm_setzero_si128();
    const __m256i thr1_256 = _mm256_set1_epi8(static_cast<char>(85));
    const __m256i thr2_256 = _mm256_set1_epi8(static_cast<char>(170));
    const __m256i ones_256 = _mm256_set1_epi8(1);
    if (count == 1) {
        for (std::size_t r = 0; r < rows; ++r) {
            __m128 vacc = _mm_setzero_ps();
            float aff_sum = 0.0f;
            const std::uint8_t* row_p = weights + r * blocks * 28;
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row_p + b * 28;
                const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                std::uint64_t hi8;
                std::uint16_t tail2;
                std::memcpy(&hi8, p + 16, 8);
                std::memcpy(&tail2, p + 24, 2);
                const __m128i hi = _mm_insert_epi16(_mm_cvtsi64_si128(static_cast<std::int64_t>(hi8)), tail2, 4);
                const __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                const __m256i v1 = _mm256_add_epi8(_mm256_add_epi8(v0, v0), v0);
                const __m256i v2 = _mm256_add_epi8(_mm256_add_epi8(v1, v1), v1);
                const __m256i v3 = _mm256_add_epi8(_mm256_add_epi8(v2, v2), v2);
                const __m256i v4 = _mm256_add_epi8(_mm256_add_epi8(v3, v3), v3);
                const __m256i u0 = ptq_to_u_avx512(v0, thr1_256, thr2_256, ones_256);
                const __m256i u1 = ptq_to_u_avx512(v1, thr1_256, thr2_256, ones_256);
                const __m256i u2 = ptq_to_u_avx512(v2, thr1_256, thr2_256, ones_256);
                const __m256i u3 = ptq_to_u_avx512(v3, thr1_256, thr2_256, ones_256);
                const __m256i u4 = ptq_to_u_avx512(v4, thr1_256, thr2_256, ones_256);
                const __m128i lu0 = _mm256_castsi256_si128(u0), hu0 = _mm256_extracti128_si256(u0, 1);
                const __m128i lu1 = _mm256_castsi256_si128(u1), hu1 = _mm256_extracti128_si256(u1, 1);
                const __m128i lu2 = _mm256_castsi256_si128(u2), hu2 = _mm256_extracti128_si256(u2, 1);
                const __m128i lu3 = _mm256_castsi256_si128(u3), hu3 = _mm256_extracti128_si256(u3, 1);
                const __m128i lu4 = _mm256_castsi256_si128(u4), hu4 = _mm256_extracti128_si256(u4, 1);
                const std::uint64_t tail8 =
                    static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu0, 4))) |
                    (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu1, 4))) << 16) |
                    (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu2, 4))) << 32) |
                    (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu3, 4))) << 48);
                const Q8ActivationBlock* ax = x + b * 4;
                const __m128i d0 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(zero, lu0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[0].values))),
                                                    lu1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[0].values + 16)));
                const __m128i d1 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(zero, lu2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[1].values))),
                                                    lu3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[1].values + 16)));
                const __m128i d2 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(zero, lu4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[2].values))),
                                                    _mm_unpacklo_epi64(hu0, hu1), _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[2].values + 16)));
                const __m128i d3 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(zero, _mm_unpacklo_epi64(hu2, hu3), _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[3].values))),
                                                    _mm_unpacklo_epi64(hu4, _mm_cvtsi64_si128(static_cast<std::int64_t>(tail8))),
                                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[3].values + 16)));
                std::uint16_t h16;
                std::memcpy(&h16, p + 26, 2);
                const float scale = _cvtsh_ss(h16);
                const __m128 vs = _mm_set1_ps(scale);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(d0), _mm_mul_ps(vs, _mm_set1_ps(ax[0].scale)), vacc);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(d1), _mm_mul_ps(vs, _mm_set1_ps(ax[1].scale)), vacc);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(d2), _mm_mul_ps(vs, _mm_set1_ps(ax[2].scale)), vacc);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(d3), _mm_mul_ps(vs, _mm_set1_ps(ax[3].scale)), vacc);
                aff_sum += scale * scaled_sums[b];
            }
            const __m128 s2 = _mm_add_ps(vacc, _mm_movehl_ps(vacc, vacc));
            const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            y[r] = _mm_cvtss_f32(s1) - aff_sum;
        }
        return;
    }
    for (std::size_t t0 = 0; t0 < count; t0 += 8) {
        const std::size_t nt = std::min<std::size_t>(8, count - t0);
        for (std::size_t r = 0; r < rows; ++r) {
            __m128 vacc[8];
            float aff[8] = {};
            for (std::size_t k = 0; k < nt; ++k) vacc[k] = _mm_setzero_ps();
            const std::uint8_t* row_p = weights + r * blocks * 28;
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row_p + b * 28;
                __m256i w0, w1, w2, w3;
                ptq_decode_block_avx512(p, thr1_256, thr2_256, ones_256, w0, w1, w2, w3);
                const __m128i w0l = _mm256_castsi256_si128(w0), w0h = _mm256_extracti128_si256(w0, 1);
                const __m128i w1l = _mm256_castsi256_si128(w1), w1h = _mm256_extracti128_si256(w1, 1);
                const __m128i w2l = _mm256_castsi256_si128(w2), w2h = _mm256_extracti128_si256(w2, 1);
                const __m128i w3l = _mm256_castsi256_si128(w3), w3h = _mm256_extracti128_si256(w3, 1);
                std::uint16_t h16;
                std::memcpy(&h16, p + 26, 2);
                const float scale = _cvtsh_ss(h16);
                const __m128 vs = _mm_set1_ps(scale);
                for (std::size_t k = 0; k < nt; ++k) {
                    const Q8ActivationBlock* ax = x + (t0 + k) * xb + b * 4;
                    const __m128i d0 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(zero, w0l, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[0].values))),
                                                        w0h, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[0].values + 16)));
                    const __m128i d1 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(zero, w1l, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[1].values))),
                                                        w1h, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[1].values + 16)));
                    const __m128i d2 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(zero, w2l, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[2].values))),
                                                        w2h, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[2].values + 16)));
                    const __m128i d3 = _mm_dpbusd_epi32(_mm_dpbusd_epi32(zero, w3l, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[3].values))),
                                                        w3h, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[3].values + 16)));
                    vacc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(d0), _mm_mul_ps(vs, _mm_set1_ps(ax[0].scale)), vacc[k]);
                    vacc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(d1), _mm_mul_ps(vs, _mm_set1_ps(ax[1].scale)), vacc[k]);
                    vacc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(d2), _mm_mul_ps(vs, _mm_set1_ps(ax[2].scale)), vacc[k]);
                    vacc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(d3), _mm_mul_ps(vs, _mm_set1_ps(ax[3].scale)), vacc[k]);
                    aff[k] += scale * scaled_sums[(t0 + k) * blocks + b];
                }
            }
            for (std::size_t k = 0; k < nt; ++k) {
                const __m128 s2 = _mm_add_ps(vacc[k], _mm_movehl_ps(vacc[k], vacc[k]));
                const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                y[(t0 + k) * rows + r] = _mm_cvtss_f32(s1) - aff[k];
            }
        }
    }
}
__attribute__((target("avx2,fma,f16c"), always_inline))
static inline __m256i ptq_to_u_avx2(__m256i v, __m256i bias, __m256i t1, __m256i t2, __m256i zero) {
    const __m256i vx = _mm256_xor_si256(v, bias);
    return _mm256_sub_epi8(zero, _mm256_add_epi8(_mm256_cmpgt_epi8(vx, t1), _mm256_cmpgt_epi8(vx, t2)));
}
__attribute__((target("avx2,fma,f16c"), always_inline))
static inline void ptq_decode_block_avx2(const std::uint8_t* p, __m256i bias, __m256i t1, __m256i t2, __m256i zero,
                                         __m256i& w0, __m256i& w1, __m256i& w2, __m256i& w3) {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    std::uint64_t hi8;
    std::uint16_t tail2;
    std::memcpy(&hi8, p + 16, 8);
    std::memcpy(&tail2, p + 24, 2);
    const __m128i hi = _mm_insert_epi16(_mm_cvtsi64_si128(static_cast<std::int64_t>(hi8)), tail2, 4);
    const __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    const __m256i v1 = _mm256_add_epi8(_mm256_add_epi8(v0, v0), v0);
    const __m256i v2 = _mm256_add_epi8(_mm256_add_epi8(v1, v1), v1);
    const __m256i v3 = _mm256_add_epi8(_mm256_add_epi8(v2, v2), v2);
    const __m256i v4 = _mm256_add_epi8(_mm256_add_epi8(v3, v3), v3);
    const __m256i u0 = ptq_to_u_avx2(v0, bias, t1, t2, zero);
    const __m256i u1 = ptq_to_u_avx2(v1, bias, t1, t2, zero);
    const __m256i u2 = ptq_to_u_avx2(v2, bias, t1, t2, zero);
    const __m256i u3 = ptq_to_u_avx2(v3, bias, t1, t2, zero);
    const __m256i u4 = ptq_to_u_avx2(v4, bias, t1, t2, zero);
    const __m128i lu0 = _mm256_castsi256_si128(u0), hu0 = _mm256_extracti128_si256(u0, 1);
    const __m128i lu1 = _mm256_castsi256_si128(u1), hu1 = _mm256_extracti128_si256(u1, 1);
    const __m128i lu2 = _mm256_castsi256_si128(u2), hu2 = _mm256_extracti128_si256(u2, 1);
    const __m128i lu3 = _mm256_castsi256_si128(u3), hu3 = _mm256_extracti128_si256(u3, 1);
    const __m128i lu4 = _mm256_castsi256_si128(u4), hu4 = _mm256_extracti128_si256(u4, 1);
    const std::uint64_t tail8 =
        static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu0, 4))) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu1, 4))) << 16) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu2, 4))) << 32) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu3, 4))) << 48);
    w0 = _mm256_inserti128_si256(_mm256_castsi128_si256(lu0), lu1, 1);
    w1 = _mm256_inserti128_si256(_mm256_castsi128_si256(lu2), lu3, 1);
    w2 = _mm256_inserti128_si256(_mm256_castsi128_si256(lu4), _mm_unpacklo_epi64(hu0, hu1), 1);
    w3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(hu2, hu3)),
                                 _mm_unpacklo_epi64(hu4, _mm_cvtsi64_si128(static_cast<std::int64_t>(tail8))), 1);
}
// Zen 3 AVX2+FMA+F16C PTQ1_0 x Q8 GEMM: register-only radix-3 unpack -> u8 in {0,1,2},
// exact 128-bit VPMADDUBSW+VPMADDWD per sub-block with NO cross-lane insert/extract/hsum
// inside the b loop, subtracting exact precomputed per-call scaled activation sums.
__attribute__((target("avx2,fma,f16c")))
static void ptq_q8_avx2_fast(const std::uint8_t* weights, const Q8ActivationBlock* x, float* y,
                             std::size_t rows, std::size_t cols, std::size_t count) {
    const std::size_t blocks = cols / 128;
    const std::size_t xb = cols / 32;
    const std::size_t total_sums = count * blocks;
    float stack_sums[1024];
    std::vector<float> heap_sums;
    float* scaled_sums = stack_sums;
    if (total_sums > 1024) { heap_sums.resize(total_sums); scaled_sums = heap_sums.data(); }
    ptq_fill_scaled_sums(x, count, xb, blocks, scaled_sums);
    const __m256i bias = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i t1 = _mm256_set1_epi8(static_cast<char>(85 ^ 0x80));
    const __m256i t2 = _mm256_set1_epi8(static_cast<char>(170 ^ 0x80));
    const __m256i zero = _mm256_setzero_si256();
    const __m128i ones16_128 = _mm_set1_epi16(1);
    if (count == 1) {
        for (std::size_t r = 0; r < rows; ++r) {
            __m128 vacc = _mm_setzero_ps();
            float aff_sum = 0.0f;
            const std::uint8_t* row_p = weights + r * blocks * 28;
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row_p + b * 28;
                const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                std::uint64_t hi8;
                std::uint16_t tail2;
                std::memcpy(&hi8, p + 16, 8);
                std::memcpy(&tail2, p + 24, 2);
                const __m128i hi = _mm_insert_epi16(_mm_cvtsi64_si128(static_cast<std::int64_t>(hi8)), tail2, 4);
                const __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                const __m256i v1 = _mm256_add_epi8(_mm256_add_epi8(v0, v0), v0);
                const __m256i v2 = _mm256_add_epi8(_mm256_add_epi8(v1, v1), v1);
                const __m256i v3 = _mm256_add_epi8(_mm256_add_epi8(v2, v2), v2);
                const __m256i v4 = _mm256_add_epi8(_mm256_add_epi8(v3, v3), v3);
                const __m256i u0 = ptq_to_u_avx2(v0, bias, t1, t2, zero);
                const __m256i u1 = ptq_to_u_avx2(v1, bias, t1, t2, zero);
                const __m256i u2 = ptq_to_u_avx2(v2, bias, t1, t2, zero);
                const __m256i u3 = ptq_to_u_avx2(v3, bias, t1, t2, zero);
                const __m256i u4 = ptq_to_u_avx2(v4, bias, t1, t2, zero);
                const __m128i lu0 = _mm256_castsi256_si128(u0), hu0 = _mm256_extracti128_si256(u0, 1);
                const __m128i lu1 = _mm256_castsi256_si128(u1), hu1 = _mm256_extracti128_si256(u1, 1);
                const __m128i lu2 = _mm256_castsi256_si128(u2), hu2 = _mm256_extracti128_si256(u2, 1);
                const __m128i lu3 = _mm256_castsi256_si128(u3), hu3 = _mm256_extracti128_si256(u3, 1);
                const __m128i lu4 = _mm256_castsi256_si128(u4), hu4 = _mm256_extracti128_si256(u4, 1);
                const std::uint64_t tail8 =
                    static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu0, 4))) |
                    (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu1, 4))) << 16) |
                    (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu2, 4))) << 32) |
                    (static_cast<std::uint64_t>(static_cast<std::uint16_t>(_mm_extract_epi16(hu3, 4))) << 48);
                const Q8ActivationBlock* ax = x + b * 4;
                const __m128i d0 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(lu0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[0].values))), ones16_128),
                    _mm_madd_epi16(_mm_maddubs_epi16(lu1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[0].values + 16))), ones16_128));
                const __m128i d1 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(lu2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[1].values))), ones16_128),
                    _mm_madd_epi16(_mm_maddubs_epi16(lu3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[1].values + 16))), ones16_128));
                const __m128i d2 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(lu4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[2].values))), ones16_128),
                    _mm_madd_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi64(hu0, hu1), _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[2].values + 16))), ones16_128));
                const __m128i d3 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi64(hu2, hu3), _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[3].values))), ones16_128),
                    _mm_madd_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi64(hu4, _mm_cvtsi64_si128(static_cast<std::int64_t>(tail8))),
                                                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[3].values + 16))), ones16_128));
                std::uint16_t h16;
                std::memcpy(&h16, p + 26, 2);
                const float scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h16)));
                const __m128 vs = _mm_set1_ps(scale);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(d0), _mm_mul_ps(vs, _mm_set1_ps(ax[0].scale)), vacc);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(d1), _mm_mul_ps(vs, _mm_set1_ps(ax[1].scale)), vacc);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(d2), _mm_mul_ps(vs, _mm_set1_ps(ax[2].scale)), vacc);
                vacc = _mm_fmadd_ps(_mm_cvtepi32_ps(d3), _mm_mul_ps(vs, _mm_set1_ps(ax[3].scale)), vacc);
                aff_sum += scale * scaled_sums[b];
            }
            const __m128 s2 = _mm_add_ps(vacc, _mm_movehl_ps(vacc, vacc));
            const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            y[r] = _mm_cvtss_f32(s1) - aff_sum;
        }
        return;
    }
    for (std::size_t t0 = 0; t0 < count; t0 += 8) {
        const std::size_t nt = std::min<std::size_t>(8, count - t0);
        for (std::size_t r = 0; r < rows; ++r) {
            __m128 vacc[8];
            float aff[8] = {};
            for (std::size_t k = 0; k < nt; ++k) vacc[k] = _mm_setzero_ps();
            const std::uint8_t* row_p = weights + r * blocks * 28;
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row_p + b * 28;
                __m256i w0, w1, w2, w3;
                ptq_decode_block_avx2(p, bias, t1, t2, zero, w0, w1, w2, w3);
                const __m128i w0l = _mm256_castsi256_si128(w0), w0h = _mm256_extracti128_si256(w0, 1);
                const __m128i w1l = _mm256_castsi256_si128(w1), w1h = _mm256_extracti128_si256(w1, 1);
                const __m128i w2l = _mm256_castsi256_si128(w2), w2h = _mm256_extracti128_si256(w2, 1);
                const __m128i w3l = _mm256_castsi256_si128(w3), w3h = _mm256_extracti128_si256(w3, 1);
                std::uint16_t h16;
                std::memcpy(&h16, p + 26, 2);
                const float scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h16)));
                const __m128 vs = _mm_set1_ps(scale);
                for (std::size_t k = 0; k < nt; ++k) {
                    const Q8ActivationBlock* ax = x + (t0 + k) * xb + b * 4;
                    const __m128i d0 = _mm_add_epi32(
                        _mm_madd_epi16(_mm_maddubs_epi16(w0l, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[0].values))), ones16_128),
                        _mm_madd_epi16(_mm_maddubs_epi16(w0h, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[0].values + 16))), ones16_128));
                    const __m128i d1 = _mm_add_epi32(
                        _mm_madd_epi16(_mm_maddubs_epi16(w1l, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[1].values))), ones16_128),
                        _mm_madd_epi16(_mm_maddubs_epi16(w1h, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[1].values + 16))), ones16_128));
                    const __m128i d2 = _mm_add_epi32(
                        _mm_madd_epi16(_mm_maddubs_epi16(w2l, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[2].values))), ones16_128),
                        _mm_madd_epi16(_mm_maddubs_epi16(w2h, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[2].values + 16))), ones16_128));
                    const __m128i d3 = _mm_add_epi32(
                        _mm_madd_epi16(_mm_maddubs_epi16(w3l, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[3].values))), ones16_128),
                        _mm_madd_epi16(_mm_maddubs_epi16(w3h, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ax[3].values + 16))), ones16_128));
                    vacc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(d0), _mm_mul_ps(vs, _mm_set1_ps(ax[0].scale)), vacc[k]);
                    vacc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(d1), _mm_mul_ps(vs, _mm_set1_ps(ax[1].scale)), vacc[k]);
                    vacc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(d2), _mm_mul_ps(vs, _mm_set1_ps(ax[2].scale)), vacc[k]);
                    vacc[k] = _mm_fmadd_ps(_mm_cvtepi32_ps(d3), _mm_mul_ps(vs, _mm_set1_ps(ax[3].scale)), vacc[k]);
                    aff[k] += scale * scaled_sums[(t0 + k) * blocks + b];
                }
            }
            for (std::size_t k = 0; k < nt; ++k) {
                const __m128 s2 = _mm_add_ps(vacc[k], _mm_movehl_ps(vacc[k], vacc[k]));
                const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                y[(t0 + k) * rows + r] = _mm_cvtss_f32(s1) - aff[k];
            }
        }
    }
}
#endif
// Shared Q3_K scale decoder: 16 signed 6-bit scales in [-32, 31] from 12 packed bytes.
static inline void decode_q3_k_scales(const std::uint8_t* p, int out[16]) {
    std::uint32_t aux[3];
    std::memcpy(aux, p + 96, 12);
    const std::uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    const std::uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    const std::uint32_t a0 = (aux[0] & km2) | ((tmp & km1) << 4);
    const std::uint32_t a1 = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    const std::uint32_t a3 = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    const std::uint32_t words[4] = {a0, a1, aux[2], a3};
    std::uint8_t raw[16];
    std::memcpy(raw, words, 16);
    for (int i = 0; i < 16; ++i) out[i] = int(raw[i]) - 32;
}
#ifdef ENGINE_QUANT_X86
namespace {
bool has_avx_vnni() {
    const auto& f = cpu_features();
    return f.avx2 && f.fma && f.f16c && f.avx_vnni;
}
bool has_avx512_vnni() {
    const auto& f = cpu_features();
    return f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni && f.f16c;
}
// Register-only horizontal sum of 4 int32 lanes (avoids store-to-load forwarding stalls).
__attribute__((target("avx2"), always_inline))
static inline int hsum128_i32(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(v);
}
__attribute__((target("avx2"), always_inline))
static inline int hsum256_i32(__m256i v) {
    return hsum128_i32(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}
// Exact signed 16-bit-safe unsigned(u8) * signed(s8) dot for 16 elements via VPMADDUBSW + VPMADDWD.
// Works even for s8 == -128 because first operand is always unsigned in [0, 3] or [0, 15] or [0, 63].
__attribute__((target("avx2"), always_inline))
static inline __m128i dot16_u8_s8_avx2(__m128i u, __m128i s) {
    return _mm_madd_epi16(_mm_maddubs_epi16(u, s), _mm_set1_epi16(1));
}
// AVX2 (VPMADDUBSW) Q2_K x Q8 dot: unsigned 2-bit plane in [0,3], no +128 bias.
__attribute__((target("avx2,fma,f16c")))
static void q2_k_q8_avx2(const std::uint8_t* weights, const Q8ActivationBlock* x, float* y,
                         std::size_t rows, std::size_t cols, std::size_t count) {
    const std::size_t blocks = cols / 256, xb = cols / 32, rowbytes = blocks * 84;
    const __m128i m3 = _mm_set1_epi8(3), ones = _mm_set1_epi8(1);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* row = weights + r * rowbytes;
        for (std::size_t t = 0; t < count; ++t) {
            const Q8ActivationBlock* ax = x + t * xb;
            float total = 0.0f;
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row + b * 84;
                const std::uint8_t* sc = p;
                const std::uint8_t* qs = p + 16;
                const float d = fp16_to_fp32_f16c(p + 80), dmin = fp16_to_fp32_f16c(p + 82);
                int is = 0;
                float sumd = 0.0f, summ = 0.0f;
                for (std::size_t chunk = 0; chunk < 2; ++chunk) {
                    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32));
                    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32 + 16));
                    for (int s = 0; s < 4; ++s) {
                        const int shift = s * 2;
                        const __m128i w0 = _mm_and_si128(_mm_srli_epi16(q0, shift), m3);
                        const __m128i w1 = _mm_and_si128(_mm_srli_epi16(q1, shift), m3);
                        const auto& act = ax[b * 8 + chunk * 4 + s];
                        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(act.values));
                        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(act.values + 16));
                        const int dq0 = hsum128_i32(dot16_u8_s8_avx2(w0, x0));
                        const int sx0 = hsum128_i32(dot16_u8_s8_avx2(ones, x0));
                        sumd += act.scale * float((sc[is] & 15) * dq0);
                        summ += act.scale * float((sc[is] >> 4) * sx0);
                        ++is;
                        const int dq1 = hsum128_i32(dot16_u8_s8_avx2(w1, x1));
                        const int sx1 = hsum128_i32(dot16_u8_s8_avx2(ones, x1));
                        sumd += act.scale * float((sc[is] & 15) * dq1);
                        summ += act.scale * float((sc[is] >> 4) * sx1);
                        ++is;
                    }
                }
                total += d * sumd - dmin * summ;
            }
            y[t * rows + r] = total;
        }
    }
}
// AVX2 (VPMADDUBSW) Q3_K x Q8 dot via unsigned plane decomposition:
//   v = q2 + 4*hbit - 4  ==>  sum(v*x) = sum(q2*x) + 4*sum(hbit*x) - 4*sum(x).
// Exact even when activation bytes include -128 (zero saturation, zero +128 bias).
__attribute__((target("avx2,fma,f16c")))
static void q3_k_q8_avx2(const std::uint8_t* weights, const Q8ActivationBlock* x, float* y,
                         std::size_t rows, std::size_t cols, std::size_t count) {
    const std::size_t blocks = cols / 256, xb = cols / 32, rowbytes = blocks * 110;
    const __m128i m3 = _mm_set1_epi8(3), m1 = _mm_set1_epi8(1);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* row = weights + r * rowbytes;
        for (std::size_t t = 0; t < count; ++t) {
            const Q8ActivationBlock* ax = x + t * xb;
            float total = 0.0f;
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row + b * 110;
                const std::uint8_t* hmask = p;
                const std::uint8_t* qs = p + 32;
                int scales[16]; decode_q3_k_scales(p, scales);
                const float d_all = fp16_to_fp32_f16c(p + 108);
                int is = 0;
                float bsum = 0.0f;
                for (std::size_t chunk = 0; chunk < 2; ++chunk) {
                    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32));
                    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32 + 16));
                    const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hmask));
                    const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hmask + 16));
                    for (int s = 0; s < 4; ++s) {
                        const int bit = int(chunk) * 4 + s;
                        const int shift = s * 2;
                        const __m128i w0 = _mm_and_si128(_mm_srli_epi16(q0, shift), m3);
                        const __m128i w1 = _mm_and_si128(_mm_srli_epi16(q1, shift), m3);
                        const __m128i hb0 = _mm_and_si128(_mm_srli_epi16(h0, bit), m1);
                        const __m128i hb1 = _mm_and_si128(_mm_srli_epi16(h1, bit), m1);
                        const auto& act = ax[b * 8 + chunk * 4 + s];
                        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(act.values));
                        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(act.values + 16));
                        const int d0 = hsum128_i32(dot16_u8_s8_avx2(w0, x0))
                                     + 4 * hsum128_i32(dot16_u8_s8_avx2(hb0, x0))
                                     - 4 * hsum128_i32(dot16_u8_s8_avx2(m1, x0));
                        bsum += act.scale * float(scales[is++] * d0);
                        const int d1 = hsum128_i32(dot16_u8_s8_avx2(w1, x1))
                                     + 4 * hsum128_i32(dot16_u8_s8_avx2(hb1, x1))
                                     - 4 * hsum128_i32(dot16_u8_s8_avx2(m1, x1));
                        bsum += act.scale * float(scales[is++] * d1);
                    }
                }
                total += d_all * bsum;
            }
            y[t * rows + r] = total;
        }
    }
}
// --- VEX AVX-VNNI (Alder Lake / Meteor Lake / Zen 5): 256-bit VEX VPDPBUSD ---
// NEVER mixes with EVEX AVX-512-VNNI; guarded strictly by has_avx_vnni().
__attribute__((target("avx2,fma,f16c,avxvnni")))
static void q4_k_q8_avxvnni(const std::uint8_t* weights, const Q8ActivationBlock* x, float* y,
                            std::size_t rows, std::size_t cols, std::size_t count) {
    const std::size_t blocks = cols / 256, xb = cols / 32, rowbytes = blocks * 144;
    const __m128i mask = _mm_set1_epi8(15);
    for (std::size_t t0 = 0; t0 < count; t0 += 8) {
        const std::size_t tn = std::min<std::size_t>(8, count - t0);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::uint8_t* row = weights + r * rowbytes;
            float totals[8] = {};
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row + b * 144;
                const std::uint8_t* sc = p + 4;
                const float d = fp16_to_fp32_f16c(p), dmin = fp16_to_fp32_f16c(p + 2);
                float sumd[8] = {}, summ[8] = {};
                for (std::size_t g = 0; g < 8; ++g) {
                    const int sca = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
                    const int mn = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
                    auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 + (g / 2) * 32));
                    auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32 + (g / 2) * 32));
                    if (g % 2) { lo = _mm_srli_epi16(lo, 4); hi = _mm_srli_epi16(hi, 4); }
                    // Unsigned 4-bit nibbles [0..15] go directly into VPDPBUSD: zero +128 bias!
                    const __m256i wu = _mm256_set_m128i(_mm_and_si128(hi, mask), _mm_and_si128(lo, mask));
                    for (std::size_t ti = 0; ti < tn; ++ti) {
                        const auto& act = x[(t0 + ti) * xb + b * 8 + g];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act.values));
                        const int dot = hsum256_i32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xv));
                        sumd[ti] += act.scale * float(sca * dot);
                        summ[ti] += act.scale * float(mn * act.sum);
                    }
                }
                for (std::size_t ti = 0; ti < tn; ++ti) totals[ti] += d * sumd[ti] - dmin * summ[ti];
            }
            for (std::size_t ti = 0; ti < tn; ++ti) y[(t0 + ti) * rows + r] = totals[ti];
        }
    }
}
__attribute__((target("avx2,fma,f16c,avxvnni")))
static void q6_k_q8_avxvnni(const std::uint8_t* weights, const Q8ActivationBlock* x, float* y,
                            std::size_t rows, std::size_t cols, std::size_t count) {
    const std::size_t blocks = cols / 256, xb = cols / 32, rowbytes = blocks * 210;
    const __m256i mask15 = _mm256_set1_epi8(15), mask3 = _mm256_set1_epi8(3), ones = _mm256_set1_epi8(1);
    for (std::size_t t0 = 0; t0 < count; t0 += 8) {
        const std::size_t tn = std::min<std::size_t>(8, count - t0);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::uint8_t* row = weights + r * rowbytes;
            float totals[8] = {};
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row + b * 210;
                const float d_blk = fp16_to_fp32_f16c(p + 208);
                int bsum[8] = {};
                for (std::size_t half = 0; half < 2; ++half) {
                    const __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + half * 64));
                    const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + half * 64 + 32));
                    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + half * 32));
                    const __m256i qs[4] = {
                        _mm256_or_si256(_mm256_and_si256(ql, mask15), _mm256_slli_epi16(_mm256_and_si256(hi, mask3), 4)),
                        _mm256_or_si256(_mm256_and_si256(qh0, mask15), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 2), mask3), 4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), mask15), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 4), mask3), 4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask15), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 6), mask3), 4)),
                    };
                    for (int part = 0; part < 4; ++part) {
                        const int s0 = int(static_cast<std::int8_t>(p[192 + half * 8 + part * 2]));
                        const int s1 = int(static_cast<std::int8_t>(p[192 + half * 8 + part * 2 + 1]));
                        for (std::size_t ti = 0; ti < tn; ++ti) {
                            const auto& act = x[(t0 + ti) * xb + b * 8 + half * 4 + part];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act.values));
                            // Unsigned 6-bit [0..63] directly in VPDPBUSD, subtract 32*sum(x): zero +128 bias!
                            const __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qs[part], xv);
                            const __m256i sx = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones, xv);
                            const __m256i adj = _mm256_sub_epi32(dp, _mm256_slli_epi32(sx, 5));
                            bsum[ti] += s0 * hsum128_i32(_mm256_castsi256_si128(adj))
                                      + s1 * hsum128_i32(_mm256_extracti128_si256(adj, 1));
                        }
                    }
                }
                for (std::size_t ti = 0; ti < tn; ++ti)
                    totals[ti] += (d_blk * x[(t0 + ti) * xb + b * 8].scale) * float(bsum[ti]);
            }
            for (std::size_t ti = 0; ti < tn; ++ti) y[(t0 + ti) * rows + r] = totals[ti];
        }
    }
}
// --- EVEX AVX-512-VNNI (Cascade Lake / Ice Lake / Zen 4/5): EVEX VPDPBUSD ---
// Distinct symbol and target attribute from VEX AVX-VNNI; guarded by has_avx512_vnni().
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c")))
static void q4_k_q8_avx512vnni(const std::uint8_t* weights, const Q8ActivationBlock* x, float* y,
                               std::size_t rows, std::size_t cols, std::size_t count) {
    const std::size_t blocks = cols / 256, xb = cols / 32, rowbytes = blocks * 144;
    const __m128i mask = _mm_set1_epi8(15);
    for (std::size_t t0 = 0; t0 < count; t0 += 8) {
        const std::size_t tn = std::min<std::size_t>(8, count - t0);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::uint8_t* row = weights + r * rowbytes;
            float totals[8] = {};
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row + b * 144;
                const std::uint8_t* sc = p + 4;
                std::uint16_t dh, mh; std::memcpy(&dh, p, 2); std::memcpy(&mh, p + 2, 2);
                const float d = _cvtsh_ss(dh), dmin = _cvtsh_ss(mh);
                float sumd[8] = {}, summ[8] = {};
                for (std::size_t g = 0; g < 8; ++g) {
                    const int sca = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
                    const int mn = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
                    auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 + (g / 2) * 32));
                    auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32 + (g / 2) * 32));
                    if (g % 2) { lo = _mm_srli_epi16(lo, 4); hi = _mm_srli_epi16(hi, 4); }
                    const __m256i wu = _mm256_set_m128i(_mm_and_si128(hi, mask), _mm_and_si128(lo, mask));
                    for (std::size_t ti = 0; ti < tn; ++ti) {
                        const auto& act = x[(t0 + ti) * xb + b * 8 + g];
                        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act.values));
                        const __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xv);
                        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(dp), _mm256_extracti128_si256(dp, 1));
                        const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
                        const int dot = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1))));
                        sumd[ti] += act.scale * float(sca * dot);
                        summ[ti] += act.scale * float(mn * act.sum);
                    }
                }
                for (std::size_t ti = 0; ti < tn; ++ti) totals[ti] += d * sumd[ti] - dmin * summ[ti];
            }
            for (std::size_t ti = 0; ti < tn; ++ti) y[(t0 + ti) * rows + r] = totals[ti];
        }
    }
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c")))
static void q6_k_q8_avx512vnni(const std::uint8_t* weights, const Q8ActivationBlock* x, float* y,
                               std::size_t rows, std::size_t cols, std::size_t count) {
    const std::size_t blocks = cols / 256, xb = cols / 32, rowbytes = blocks * 210;
    const __m256i mask15 = _mm256_set1_epi8(15), mask3 = _mm256_set1_epi8(3), ones = _mm256_set1_epi8(1);
    for (std::size_t t0 = 0; t0 < count; t0 += 8) {
        const std::size_t tn = std::min<std::size_t>(8, count - t0);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::uint8_t* row = weights + r * rowbytes;
            float totals[8] = {};
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::uint8_t* p = row + b * 210;
                std::uint16_t dh; std::memcpy(&dh, p + 208, 2);
                const float d_blk = _cvtsh_ss(dh);
                int bsum[8] = {};
                for (std::size_t half = 0; half < 2; ++half) {
                    const __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + half * 64));
                    const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + half * 64 + 32));
                    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + half * 32));
                    const __m256i qs[4] = {
                        _mm256_or_si256(_mm256_and_si256(ql, mask15), _mm256_slli_epi16(_mm256_and_si256(hi, mask3), 4)),
                        _mm256_or_si256(_mm256_and_si256(qh0, mask15), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 2), mask3), 4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), mask15), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 4), mask3), 4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask15), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 6), mask3), 4)),
                    };
                    for (int part = 0; part < 4; ++part) {
                        const int s0 = int(static_cast<std::int8_t>(p[192 + half * 8 + part * 2]));
                        const int s1 = int(static_cast<std::int8_t>(p[192 + half * 8 + part * 2 + 1]));
                        for (std::size_t ti = 0; ti < tn; ++ti) {
                            const auto& act = x[(t0 + ti) * xb + b * 8 + half * 4 + part];
                            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act.values));
                            const __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qs[part], xv);
                            const __m256i sx = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones, xv);
                            const __m256i adj = _mm256_sub_epi32(dp, _mm256_slli_epi32(sx, 5));
                            __m128i lo = _mm256_castsi256_si128(adj), h2 = _mm256_extracti128_si256(adj, 1);
                            lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
                            lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
                            h2 = _mm_add_epi32(h2, _mm_shuffle_epi32(h2, _MM_SHUFFLE(1, 0, 3, 2)));
                            h2 = _mm_add_epi32(h2, _mm_shuffle_epi32(h2, _MM_SHUFFLE(2, 3, 0, 1)));
                            bsum[ti] += s0 * _mm_cvtsi128_si32(lo) + s1 * _mm_cvtsi128_si32(h2);
                        }
                    }
                }
                for (std::size_t ti = 0; ti < tn; ++ti)
                    totals[ti] += (d_blk * x[(t0 + ti) * xb + b * 8].scale) * float(bsum[ti]);
            }
            for (std::size_t ti = 0; ti < tn; ++ti) y[(t0 + ti) * rows + r] = totals[ti];
        }
    }
}
} // namespace
#endif
bool gemv_q2_k_scalar(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = 84;
    if (cols % 256 || (cols / 256 && rows > std::numeric_limits<std::size_t>::max() / (cols / 256)) ||
        rows * (cols / 256) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    if (rows && cols && (!a || !x || !y)) return false;
    const auto blocks = cols / 256;
    for (std::size_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < blocks; ++b) {
            float vals[256];
            dequant_k_block(10, a + (r * blocks + b) * bytes, vals);
            for (std::size_t j = 0; j < 256; ++j) sum += vals[j] * x[b * 256 + j];
        }
        y[r] = sum;
    }
    return true;
}
const char* quant_int8_backend_name() {
#ifdef ENGINE_QUANT_X86
    static const bool avx512vnni = has_avx512_vnni();
    static const bool avxvnni = has_avx_vnni();
    static const bool avx2 = has_avx2_fma();
    if (avx512vnni) return "avx512-vnni";
    if (avxvnni) return "avx-vnni";
    if (avx2) return "avx2-maddubs";
#endif
    return "scalar";
}
bool gemm_q8_activations(std::uint32_t type,const std::uint8_t* weights,const Q8ActivationBlock* x,float* y,
                         std::size_t rows,std::size_t cols,std::size_t count,bool cache_k) {
    if(type==10){
        const auto max=std::numeric_limits<std::size_t>::max();
        if(cols%256||(count&&rows&&!y)||(count&&cols&&!x)||(rows&&cols&&!weights)||
           (rows&&count>max/rows)||(cols/32&&count>max/(cols/32))||
           (cols/256&&rows>max/(cols/256))||rows*(cols/256)>max/84)return false;
        if(!count||!rows)return true;
        if(!cols){std::fill_n(y,rows*count,0.0f);return true;}
#ifdef ENGINE_QUANT_X86
        static const bool avx2f16c=has_avx2_fma() && cpu_features().f16c;
        if(avx2f16c){q2_k_q8_avx2(weights,x,y,rows,cols,count);return true;}
#endif
        const auto blocks=cols/256,xb=cols/32;
        for(std::size_t r=0;r<rows;++r)for(std::size_t t=0;t<count;++t){
            float total=0.0f;
            for(std::size_t b=0;b<blocks;++b){
                const auto* p=weights+(r*blocks+b)*84;
                const auto* sc=p; const auto* qs=p+16;
                const float d=fp16_to_fp32(p+80), dmin=fp16_to_fp32(p+82);
                int is=0; float sumd=0.0f, summ=0.0f;
                for(std::size_t chunk=0;chunk<2;++chunk){
                    const auto* q=qs+chunk*32;
                    for(int s=0;s<4;++s){
                        const int shift=s*2; const auto& act=x[t*xb+b*8+chunk*4+s];
                        int dq0=0,sx0=0,dq1=0,sx1=0;
                        for(int l=0;l<16;++l){const int xv=int(act.values[l]); dq0+=int((q[l]>>shift)&3)*xv; sx0+=xv;}
                        sumd+=act.scale*float((sc[is]&15)*dq0); summ+=act.scale*float((sc[is]>>4)*sx0); ++is;
                        for(int l=16;l<32;++l){const int xv=int(act.values[l]); dq1+=int((q[l]>>shift)&3)*xv; sx1+=xv;}
                        sumd+=act.scale*float((sc[is]&15)*dq1); summ+=act.scale*float((sc[is]>>4)*sx1); ++is;
                    }
                }
                total+=d*sumd-dmin*summ;
            }
            y[t*rows+r]=total;
        }
        return true;
    }
    if(type==11){
        const auto max=std::numeric_limits<std::size_t>::max();
        if(cols%256||(count&&rows&&!y)||(count&&cols&&!x)||(rows&&cols&&!weights)||
           (rows&&count>max/rows)||(cols/32&&count>max/(cols/32))||
           (cols/256&&rows>max/(cols/256))||rows*(cols/256)>max/110)return false;
        if(!count||!rows)return true;
        if(!cols){std::fill_n(y,rows*count,0.0f);return true;}
#ifdef ENGINE_QUANT_X86
        static const bool avx2f16c=has_avx2_fma() && cpu_features().f16c;
        if(avx2f16c){q3_k_q8_avx2(weights,x,y,rows,cols,count);return true;}
#endif
        const auto blocks=cols/256,xb=cols/32;
        for(std::size_t r=0;r<rows;++r)for(std::size_t t=0;t<count;++t){
            float total=0.0f;
            for(std::size_t b=0;b<blocks;++b){
                const auto* p=weights+(r*blocks+b)*110;
                const auto* hmask=p; const auto* qs=p+32;
                int scales[16]; decode_q3_k_scales(p,scales);
                const float d_all=fp16_to_fp32(p+108);
                int is=0; float bsum=0.0f;
                for(std::size_t chunk=0;chunk<2;++chunk){
                    const auto* q=qs+chunk*32;
                    for(int s=0;s<4;++s){
                        const int bit=int(chunk)*4+s, shift=s*2;
                        const auto& act=x[t*xb+b*8+chunk*4+s];
                        int d0=0,d1=0;
                        for(int l=0;l<16;++l){const int v=int((q[l]>>shift)&3)+((hmask[l]&(1u<<bit))?0:-4); d0+=v*int(act.values[l]);}
                        bsum+=act.scale*float(scales[is++]*d0);
                        for(int l=16;l<32;++l){const int v=int((q[l]>>shift)&3)+((hmask[l]&(1u<<bit))?0:-4); d1+=v*int(act.values[l]);}
                        bsum+=act.scale*float(scales[is++]*d1);
                    }
                }
                total+=d_all*bsum;
            }
            y[t*rows+r]=total;
        }
        return true;
    }
    if(type==14){
        const auto max=std::numeric_limits<std::size_t>::max();
        if(cols%256||(count&&rows&&!y)||(count&&cols&&!x)||(rows&&cols&&!weights)||(rows&&count>max/rows)||(cols/32&&count>max/(cols/32))||(cols/256&&rows>max/(cols/256))||rows*(cols/256)>max/210)return false;
        // Q8_K has one FP32 scale for each eight consecutive 32-element blocks.
        for(std::size_t t=0;t<count;++t)for(std::size_t b=0;b<cols/256;++b){const auto* blocks=x+t*(cols/32)+b*8;if(!std::isfinite(blocks[0].scale))return false;for(int i=1;i<8;++i)if(blocks[i].scale!=blocks[0].scale)return false;}
#ifdef ENGINE_QUANT_X86
        static const bool vnni512=has_avx512_vnni();
        static const bool vnni256=has_avx_vnni();
        if(vnni512){q6_k_q8_avx512vnni(weights,x,y,rows,cols,count);return true;}
        if(vnni256){q6_k_q8_avxvnni(weights,x,y,rows,cols,count);return true;}
        if(cpu_features().avx2){q6_k_q8_avx(weights,x,y,rows,cols,count);return true;}
#endif
        for(std::size_t r=0;r<rows;++r)for(std::size_t t=0;t<count;++t){float sums[8]={};
            for(std::size_t b=0;b<cols/256;++b){const auto* p=weights+(r*(cols/256)+b)*210;int accum[8]={};
                for(std::size_t i=0;i<256;++i){const auto half=i/128,local=i%128,part=local/32,lane=local%32;const auto raw=p[half*64+(part%2)*32+lane];const int lo=part<2?raw&15:raw>>4;const int hi=(p[128+half*32+lane]>>(2*part))&3;const auto rawscale=p[192+half*8+part*2+lane/16];const int scale=rawscale<128?int(rawscale):int(rawscale)-256;const auto& act=x[t*(cols/32)+b*8+i/32];accum[i%8]+=scale*((lo|(hi<<4))-32)*int(act.values[i%32]);}
                const auto d=fp16_to_fp32(p+208)*x[t*(cols/32)+b*8].scale;for(int i=0;i<8;++i)sums[i]+=d*float(accum[i]);
            }float sum=0;for(float v:sums)sum+=v;y[t*rows+r]=sum;
        }return true;
    }
    if(type==143) {
        const auto max=std::numeric_limits<std::size_t>::max();
        if(cols%128 || (count && rows && !y) || (count && cols && !x) || (rows && cols && !weights) ||
           (rows && count>max/rows) || (cols/32 && count>max/(cols/32)) ||
           (cols/128 && rows>max/(cols/128)) || rows*(cols/128)>max/28)return false;
#ifdef ENGINE_QUANT_X86
        static const bool vnni512 = has_avx512_vnni();
        static const bool avx2_f16c = cpu_features().avx2 && cpu_features().fma && cpu_features().f16c;
        if (vnni512) { ptq_q8_avx512_vnni(weights, x, y, rows, cols, count); return true; }
        if (avx2_f16c) { ptq_q8_avx2_fast(weights, x, y, rows, cols, count); return true; }
        if (cpu_features().avx2) { ptq_q8_avx(weights, x, y, rows, cols, count); return true; }
#endif
        for(std::size_t r=0;r<rows;++r)for(std::size_t t=0;t<count;++t) {
            float sum=0;
            for(std::size_t b=0;b<cols/128;++b) {
                const auto* p=weights+(r*(cols/128)+b)*28;
                constexpr unsigned powers[]={1,3,9,27,81};int q[128];std::size_t n=0;
                for(std::size_t group=0;group<2;++group){const auto width=group?8u:16u,offset=group?16u:0u;
                    for(auto power:powers)for(std::size_t j=0;j<width;++j)q[n++]=int((unsigned(std::uint8_t(unsigned(p[offset+j])*power))*3)>>8)-1;}
                for(std::size_t power=0;power<4;++power)for(std::size_t j=0;j<2;++j)q[n++]=int((unsigned(std::uint8_t(unsigned(p[24+j])*powers[power]))*3)>>8)-1;
                float partial=0;
                for(std::size_t sub=0;sub<4;++sub){const auto& act=x[t*(cols/32)+b*4+sub];int dot=0;for(std::size_t j=0;j<32;++j)dot+=q[sub*32+j]*int(act.values[j]);partial+=act.scale*float(dot);}
                sum+=fp16_to_fp32(p+26)*partial;
            }
            y[t*rows+r]=sum;
        }
        return true;
    }
    if((type!=20 && type!=12 && type!=6 && type!=7 && type!=8) || (type==12?cols%256:cols%32) ||
       (count && rows && !y) || (count && cols && !x) || (rows && cols && !weights) ||
       (rows && count>std::numeric_limits<std::size_t>::max()/rows) ||
       (cols/32 && count>std::numeric_limits<std::size_t>::max()/(cols/32)))return false;
    const auto blocks=type==12?cols/256:cols/32;const auto bytes=type==12?144u:type==20?18u:type==6?22u:type==7?24u:34u;
    if((blocks && rows>std::numeric_limits<std::size_t>::max()/blocks) || rows*blocks>std::numeric_limits<std::size_t>::max()/bytes)return false;
    if(!count || !rows)return true;
    if(!cols){std::fill_n(y,rows*count,0.0f);return true;}
#ifdef ENGINE_QUANT_X86
    static const bool vnni512=has_avx512_vnni();
    static const bool vnni256=has_avx_vnni();
    static const bool avx=has_avx2_fma();
    if(type==12 && vnni512){q4_k_q8_avx512vnni(weights,x,y,rows,cols,count);return true;}
    if(type==12 && vnni256){q4_k_q8_avxvnni(weights,x,y,rows,cols,count);return true;}
    if(avx){if(cache_k && type==12)gemm_q8_avx<true>(type,weights,x,y,rows,cols,count);else gemm_q8_avx<false>(type,weights,x,y,rows,cols,count);return true;}
#endif
    const auto rowbytes=blocks*bytes,xb=cols/32;
    for(std::size_t r=0;r<rows;++r)for(std::size_t t=0;t<count;++t){float sum=0;
        for(std::size_t b=0;b<xb;++b){float weights32[256];
            if(type==8){const auto* p=weights+r*rowbytes+b*34;const auto scale=fp16_to_fp32(p);for(int j=0;j<32;++j)weights32[j]=scale*(p[2+j]<128?int(p[2+j]):int(p[2+j])-256);}
            else if(type!=12)dequant_32_block(type,weights+r*rowbytes+b*bytes,weights32);
            else {float full[256];dequant_k_block(12,weights+r*rowbytes+(b/8)*144,full);std::copy_n(full+(b%8)*32,32,weights32);}
            const auto& v=x[t*xb+b];for(std::size_t j=0;j<32;++j)sum+=weights32[j]*float(v.values[j])*v.scale;
            if(type==7)sum+=fp16_to_fp32(weights+r*rowbytes+b*bytes+2)*(v.affine_sum-v.scale*float(v.sum));
        }y[t*rows+r]=sum;
    }
    return true;
}
#ifdef ENGINE_QUANT_X86
static bool has_avx1_sse42() {
    const auto& f = cpu_features();
    return f.avx && f.sse4_2 && f.ssse3;
}

// Helper for Sandy Bridge / Xeon E5-2470 (AVX1 + SSE4.2 + SSSE3; no AVX2, FMA, or F16C).
// Inlined FP16->FP32 avoids catastrophic AVX-to-legacy-SSE transition stalls on out-of-line calls.
__attribute__((target("avx,sse4.2,ssse3"), always_inline))
static inline float fp16_to_fp32_avx1(const std::uint8_t* p) {
    std::uint16_t h; std::memcpy(&h, p, 2);
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1fu;
    const std::uint32_t mant = h & 0x03ffu;
    std::uint32_t bits;
    if (__builtin_expect(exp != 0 && exp != 31, 1)) {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    } else if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14; std::uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            bits = sign | (std::uint32_t(e + 127) << 23) | ((m & 0x03ffu) << 13);
        }
    } else {
        bits = sign | 0x7f800000u | (mant << 13);
    }
    float out; std::memcpy(&out, &bits, 4); return out;
}
// Converts 8 x int32 (in two 128-bit SSE registers) to one 256-bit AVX float vector.
__attribute__((target("avx,sse4.2,ssse3"), always_inline))
static inline __m256 cvt8_i32_to_ps_avx1(__m128i lo4, __m128i hi4) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(lo4)), _mm_cvtepi32_ps(hi4), 1);
}
__attribute__((target("avx,sse4.2,ssse3"), always_inline))
static inline __m256 cvt8_s8_to_ps_avx1(__m128i bytes) {
    return cvt8_i32_to_ps_avx1(_mm_cvtepi8_epi32(bytes), _mm_cvtepi8_epi32(_mm_srli_si128(bytes, 4)));
}
__attribute__((target("avx,sse4.2,ssse3"), always_inline))
static inline __m256 cvt8_u8_to_ps_avx1(__m128i bytes) {
    return cvt8_i32_to_ps_avx1(_mm_cvtepu8_epi32(bytes), _mm_cvtepu8_epi32(_mm_srli_si128(bytes, 4)));
}
__attribute__((target("avx,sse4.2,ssse3"), always_inline))
static inline float sum8_avx1(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_shuffle_ps(x, x, 1));
    return _mm_cvtss_f32(x);
}
__attribute__((target("avx,sse4.2,ssse3"), always_inline))
static inline __m256 macc_avx1(__m256 a, __m256 b, __m256 acc) {
    return _mm256_add_ps(acc, _mm256_mul_ps(a, b));
}

template<bool q4>
__attribute__((target("avx,sse4.2,ssse3")))
static bool gemv_avx1(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = q4 ? 18 : 34;
    if (cols % 32 || (cols / 32 && rows > std::numeric_limits<std::size_t>::max() / (cols / 32)) ||
        rows * (cols / 32) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    const auto blocks = cols / 32;
    const __m128i mask = _mm_set1_epi8(15);
    const __m128i eight = _mm_set1_epi32(8);
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const __m256 scale = _mm256_set1_ps(fp16_to_fp32_avx1(p));
            const float* v = x + b * 32;
            __m256 b0 = _mm256_setzero_ps(), b1 = b0;
            if constexpr (q4) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
                const __m128i lo = _mm_and_si128(raw, mask);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
                const __m256 w0 = cvt8_i32_to_ps_avx1(_mm_sub_epi32(_mm_cvtepu8_epi32(lo), eight),
                                                     _mm_sub_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(lo, 4)), eight));
                const __m256 w1 = cvt8_i32_to_ps_avx1(_mm_sub_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(lo, 8)), eight),
                                                     _mm_sub_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(lo, 12)), eight));
                const __m256 w2 = cvt8_i32_to_ps_avx1(_mm_sub_epi32(_mm_cvtepu8_epi32(hi), eight),
                                                     _mm_sub_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(hi, 4)), eight));
                const __m256 w3 = cvt8_i32_to_ps_avx1(_mm_sub_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(hi, 8)), eight),
                                                     _mm_sub_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(hi, 12)), eight));
                b0 = macc_avx1(w2, _mm256_loadu_ps(v + 16), _mm256_mul_ps(w0, _mm256_loadu_ps(v)));
                b1 = macc_avx1(w3, _mm256_loadu_ps(v + 24), _mm256_mul_ps(w1, _mm256_loadu_ps(v + 8)));
            } else {
                const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
                const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 18));
                b0 = macc_avx1(cvt8_s8_to_ps_avx1(_mm_srli_si128(r0, 8)), _mm256_loadu_ps(v + 8),
                               _mm256_mul_ps(cvt8_s8_to_ps_avx1(r0), _mm256_loadu_ps(v)));
                b1 = macc_avx1(cvt8_s8_to_ps_avx1(_mm_srli_si128(r1, 8)), _mm256_loadu_ps(v + 24),
                               _mm256_mul_ps(cvt8_s8_to_ps_avx1(r1), _mm256_loadu_ps(v + 16)));
            }
            s0 = macc_avx1(b0, scale, s0);
            s1 = macc_avx1(b1, scale, s1);
        }
        y[r] = sum8_avx1(_mm256_add_ps(s0, s1));
    }
    return true;
}

__attribute__((target("avx,sse4.2,ssse3")))
static bool gemv_iq4_avx1(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = 18;
    if (cols % 32 || (cols / 32 && rows > std::numeric_limits<std::size_t>::max() / (cols / 32)) ||
        rows * (cols / 32) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    const __m128i table = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m128i mask = _mm_set1_epi8(15);
    const auto blocks = cols / 32;
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
            const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(raw, mask));
            const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
            const __m256 scale = _mm256_set1_ps(fp16_to_fp32_avx1(p));
            const float* v = x + b * 32;
            __m256 b0 = macc_avx1(cvt8_s8_to_ps_avx1(hi), _mm256_loadu_ps(v + 16),
                                  _mm256_mul_ps(cvt8_s8_to_ps_avx1(lo), _mm256_loadu_ps(v)));
            __m256 b1 = macc_avx1(cvt8_s8_to_ps_avx1(_mm_srli_si128(hi, 8)), _mm256_loadu_ps(v + 24),
                                  _mm256_mul_ps(cvt8_s8_to_ps_avx1(_mm_srli_si128(lo, 8)), _mm256_loadu_ps(v + 8)));
            s0 = macc_avx1(b0, scale, s0);
            s1 = macc_avx1(b1, scale, s1);
        }
        y[r] = sum8_avx1(_mm256_add_ps(s0, s1));
    }
    return true;
}

__attribute__((target("avx,sse4.2,ssse3")))
static bool gemv_q4_k_avx1(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = 144;
    if (cols % 256 || (cols / 256 && rows > std::numeric_limits<std::size_t>::max() / (cols / 256)) ||
        rows * (cols / 256) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    const auto blocks = cols / 256;
    const __m128i mask = _mm_set1_epi8(15);
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const auto* sc = p + 4; const auto* qs = p + 16;
            const float d = fp16_to_fp32_avx1(p), dmin = fp16_to_fp32_avx1(p + 2);
            for (std::size_t j = 0; j < 4; ++j) {
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + j * 32));
                const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + j * 32 + 16));
                for (std::size_t side = 0; side < 2; ++side) {
                    const std::size_t g = j * 2 + side;
                    const unsigned sca = g < 4 ? (sc[g] & 63) : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
                    const unsigned mn = g < 4 ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
                    const __m256 vs = _mm256_set1_ps(d * sca), vm = _mm256_set1_ps(dmin * mn);
                    const __m128i a0 = _mm_and_si128(side ? _mm_srli_epi16(raw0, 4) : raw0, mask);
                    const __m128i a1 = _mm_and_si128(side ? _mm_srli_epi16(raw1, 4) : raw1, mask);
                    const float* v = x + b * 256 + g * 32;
                    s0 = macc_avx1(_mm256_sub_ps(_mm256_mul_ps(vs, cvt8_u8_to_ps_avx1(a0)), vm), _mm256_loadu_ps(v), s0);
                    s1 = macc_avx1(_mm256_sub_ps(_mm256_mul_ps(vs, cvt8_u8_to_ps_avx1(_mm_srli_si128(a0, 8))), vm), _mm256_loadu_ps(v + 8), s1);
                    s2 = macc_avx1(_mm256_sub_ps(_mm256_mul_ps(vs, cvt8_u8_to_ps_avx1(a1)), vm), _mm256_loadu_ps(v + 16), s2);
                    s3 = macc_avx1(_mm256_sub_ps(_mm256_mul_ps(vs, cvt8_u8_to_ps_avx1(_mm_srli_si128(a1, 8))), vm), _mm256_loadu_ps(v + 24), s3);
                }
            }
        }
        y[r] = sum8_avx1(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    }
    return true;
}

template<int type>
__attribute__((target("avx,sse4.2,ssse3")))
static bool gemv_k_avx1(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = type == 13 ? 176 : 210;
    if (cols % 256 || (cols / 256 && rows > std::numeric_limits<std::size_t>::max() / (cols / 256)) ||
        rows * (cols / 256) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    const auto blocks = cols / 256;
    const __m128i mask15 = _mm_set1_epi8(15), mask3 = _mm_set1_epi8(3), zero = _mm_setzero_si128();
    const __m128i bit16 = _mm_set1_epi8(16), c32 = _mm_set1_epi8(32);
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 sum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const float d = fp16_to_fp32_avx1(p + (type == 13 ? 0 : 208));
            const float dmin = type == 13 ? fp16_to_fp32_avx1(p + 2) : 0.f;
            for (std::size_t g = 0; g < 8; ++g) {
                __m128i qlo, qhi; float scale0, scale1, offset = 0;
                if constexpr (type == 13) {
                    const auto* sc = p + 4;
                    const int sca = g < 4 ? (sc[g] & 63) : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
                    const int mn = g < 4 ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
                    scale0 = scale1 = d * sca; offset = dmin * mn;
                    const __m128i bit = _mm_set1_epi8(static_cast<char>(1u << g));
                    __m128i l0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48 + (g / 2) * 32));
                    __m128i l1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 64 + (g / 2) * 32));
                    if (g % 2) { l0 = _mm_srli_epi16(l0, 4); l1 = _mm_srli_epi16(l1, 4); }
                    l0 = _mm_and_si128(l0, mask15); l1 = _mm_and_si128(l1, mask15);
                    const __m128i h0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)), bit), zero), bit16);
                    const __m128i h1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)), bit), zero), bit16);
                    qlo = _mm_or_si128(l0, h0); qhi = _mm_or_si128(l1, h1);
                } else {
                    const auto half = g / 4, part = g % 4;
                    __m128i l0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + half * 64 + (part % 2) * 32));
                    __m128i l1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + half * 64 + (part % 2) * 32 + 16));
                    if (part >= 2) { l0 = _mm_srli_epi16(l0, 4); l1 = _mm_srli_epi16(l1, 4); }
                    l0 = _mm_and_si128(l0, mask15); l1 = _mm_and_si128(l1, mask15);
                    const __m128i h0 = _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 128 + half * 32)), int(2 * part)), mask3);
                    const __m128i h1 = _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 144 + half * 32)), int(2 * part)), mask3);
                    qlo = _mm_sub_epi8(_mm_or_si128(l0, _mm_slli_epi16(h0, 4)), c32);
                    qhi = _mm_sub_epi8(_mm_or_si128(l1, _mm_slli_epi16(h1, 4)), c32);
                    const auto* scales = p + 192 + half * 8 + part * 2;
                    const int s0 = scales[0] < 128 ? scales[0] : int(scales[0]) - 256;
                    const int s1 = scales[1] < 128 ? scales[1] : int(scales[1]) - 256;
                    scale0 = d * s0; scale1 = d * s1;
                }
                const float* v = x + b * 256 + g * 32;
                const __m256 vs0 = _mm256_set1_ps(scale0), vs1 = _mm256_set1_ps(scale1), vm = _mm256_set1_ps(offset);
                for (int k = 0; k < 4; ++k) {
                    __m128i lane = k < 2 ? qlo : qhi;
                    if (k % 2) lane = _mm_srli_si128(lane, 8);
                    __m256 w = _mm256_mul_ps(type == 13 ? cvt8_u8_to_ps_avx1(lane) : cvt8_s8_to_ps_avx1(lane), k < 2 ? vs0 : vs1);
                    if constexpr (type == 13) w = _mm256_sub_ps(w, vm);
                    sum[k] = macc_avx1(w, _mm256_loadu_ps(v + 8 * k), sum[k]);
                }
            }
        }
        y[r] = sum8_avx1(_mm256_add_ps(_mm256_add_ps(sum[0], sum[1]), _mm256_add_ps(sum[2], sum[3])));
    }
    return true;
}

__attribute__((target("avx,sse4.2,ssse3")))
static bool gemv_iq4_xs_avx1(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = 136, block = 256;
    const auto max = std::numeric_limits<std::size_t>::max();
    if (cols % block || (cols / block && rows > max / (cols / block)) || rows * (cols / block) > max / bytes) return false;
    const auto blocks = cols / block;
    const __m128i table = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    const __m128i mask = _mm_set1_epi8(15);
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const float d = fp16_to_fp32_avx1(p);
            const unsigned high = unsigned(p[2]) | (unsigned(p[3]) << 8);
            for (std::size_t g = 0; g < 8; ++g) {
                const unsigned ls = ((p[4 + g / 2] >> (4 * (g % 2))) & 15) | (((high >> (2 * g)) & 3) << 4);
                const __m256 scale = _mm256_set1_ps(d * (int(ls) - 32));
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8 + g * 16));
                const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(raw, mask));
                const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
                const float* v = x + b * 256 + g * 32;
                __m256 b0 = macc_avx1(cvt8_s8_to_ps_avx1(hi), _mm256_loadu_ps(v + 16),
                                      _mm256_mul_ps(cvt8_s8_to_ps_avx1(lo), _mm256_loadu_ps(v)));
                __m256 b1 = macc_avx1(cvt8_s8_to_ps_avx1(_mm_srli_si128(hi, 8)), _mm256_loadu_ps(v + 24),
                                      _mm256_mul_ps(cvt8_s8_to_ps_avx1(_mm_srli_si128(lo, 8)), _mm256_loadu_ps(v + 8)));
                s0 = macc_avx1(b0, scale, s0);
                s1 = macc_avx1(b1, scale, s1);
            }
        }
        y[r] = sum8_avx1(_mm256_add_ps(s0, s1));
    }
    return true;
}

__attribute__((target("avx,sse4.2,ssse3")))
static bool gemv_q3_k_avx1(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = 110;
    if (cols % 256 || (cols / 256 && rows > std::numeric_limits<std::size_t>::max() / (cols / 256)) ||
        rows * (cols / 256) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    const auto blocks = cols / 256;
    const __m128i mask3 = _mm_set1_epi8(3), zero128 = _mm_setzero_si128(), four = _mm_set1_epi32(4);
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const auto* masks = p; const auto* qs = p + 32; const auto* scales = p + 96;
            const float d = fp16_to_fp32_avx1(p + 108);
            const __m128i hm_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(masks));
            const __m128i hm_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(masks + 16));
            for (std::size_t half_index = 0; half_index < 2; ++half_index) {
                const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + half_index * 32));
                const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + half_index * 32 + 16));
                for (std::size_t chunk = 0; chunk < 4; ++chunk) {
                    const __m128i ql = _mm_and_si128(_mm_srli_epi16(q_lo, int(2 * chunk)), mask3);
                    const __m128i qh = _mm_and_si128(_mm_srli_epi16(q_hi, int(2 * chunk)), mask3);
                    const __m128i bit = _mm_set1_epi8(static_cast<char>(1u << (half_index * 4 + chunk)));
                    const __m128i sub_lo = _mm_cmpeq_epi8(_mm_and_si128(hm_lo, bit), zero128);
                    const __m128i sub_hi = _mm_cmpeq_epi8(_mm_and_si128(hm_hi, bit), zero128);
                    for (std::size_t side = 0; side < 2; ++side) {
                        const std::size_t group = half_index * 8 + chunk * 2 + side;
                        const unsigned lo = (scales[group % 8] >> (group < 8 ? 0 : 4)) & 15;
                        const unsigned hi = (scales[8 + group % 4] >> (2 * (group / 4))) & 3;
                        const __m256 scale = _mm256_set1_ps(d * (int(lo | (hi << 4)) - 32));
                        const __m128i qb = side ? qh : ql;
                        const __m128i sb = side ? sub_hi : sub_lo;
                        const __m128i i0a = _mm_sub_epi32(_mm_cvtepu8_epi32(qb), _mm_and_si128(_mm_cvtepi8_epi32(sb), four));
                        const __m128i i0b = _mm_sub_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(qb, 4)), _mm_and_si128(_mm_cvtepi8_epi32(_mm_srli_si128(sb, 4)), four));
                        const __m128i i1a = _mm_sub_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(qb, 8)), _mm_and_si128(_mm_cvtepi8_epi32(_mm_srli_si128(sb, 8)), four));
                        const __m128i i1b = _mm_sub_epi32(_mm_cvtepu8_epi32(_mm_srli_si128(qb, 12)), _mm_and_si128(_mm_cvtepi8_epi32(_mm_srli_si128(sb, 12)), four));
                        const float* v = x + b * 256 + group * 16;
                        s0 = macc_avx1(_mm256_mul_ps(cvt8_i32_to_ps_avx1(i0a, i0b), scale), _mm256_loadu_ps(v), s0);
                        s1 = macc_avx1(_mm256_mul_ps(cvt8_i32_to_ps_avx1(i1a, i1b), scale), _mm256_loadu_ps(v + 8), s1);
                    }
                }
            }
        }
        y[r] = sum8_avx1(_mm256_add_ps(s0, s1));
    }
    return true;
}
__attribute__((target("avx2,fma")))
static bool gemv_q2_k_avx(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = 84;
    if (cols % 256 || (cols / 256 && rows > std::numeric_limits<std::size_t>::max() / (cols / 256)) ||
        rows * (cols / 256) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    if (rows && cols && (!a || !x || !y)) return false;
    const auto blocks = cols / 256;
    const __m128i mask3 = _mm_set1_epi8(3);
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const auto* scales = p;
            const auto* qs = p + 16;
            const float d = fp16_to_fp32(p + 80);
            const float dmin = fp16_to_fp32(p + 82);
            std::size_t is = 0, out_i = 0;
            for (std::size_t chunk = 0; chunk < 2; ++chunk) {
                const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32));
                const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32 + 16));
                for (int shift = 0; shift < 8; shift += 2) {
                    const __m128i ql = _mm_and_si128(_mm_srli_epi16(q_lo, shift), mask3);
                    const __m128i qh = _mm_and_si128(_mm_srli_epi16(q_hi, shift), mask3);
                    const __m256 dl0 = _mm256_set1_ps(d * float(scales[is] & 15));
                    const __m256 ml0 = _mm256_set1_ps(dmin * float(scales[is] >> 4));
                    ++is;
                    const float* v0 = x + b * 256 + out_i;
                    const __m256 w0 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(ql)), dl0, ml0);
                    const __m256 w1 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(ql, 8))), dl0, ml0);
                    s0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(v0), s0);
                    s1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(v0 + 8), s1);
                    out_i += 16;

                    const __m256 dl1 = _mm256_set1_ps(d * float(scales[is] & 15));
                    const __m256 ml1 = _mm256_set1_ps(dmin * float(scales[is] >> 4));
                    ++is;
                    const float* v1 = x + b * 256 + out_i;
                    const __m256 w2 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qh)), dl1, ml1);
                    const __m256 w3 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qh, 8))), dl1, ml1);
                    s0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(v1), s0);
                    s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(v1 + 8), s1);
                    out_i += 16;
                }
            }
        }
        y[r] = sum8(_mm256_add_ps(s0, s1));
    }
    return true;
}

__attribute__((target("avx2,fma,f16c")))
static bool gemv_q2_k_avx_f16c(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = 84;
    if (cols % 256 || (cols / 256 && rows > std::numeric_limits<std::size_t>::max() / (cols / 256)) ||
        rows * (cols / 256) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    if (rows && cols && (!a || !x || !y)) return false;
    const auto blocks = cols / 256;
    const __m128i mask3 = _mm_set1_epi8(3);
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const auto* scales = p;
            const auto* qs = p + 16;
            const float d = fp16_to_fp32_f16c(p + 80);
            const float dmin = fp16_to_fp32_f16c(p + 82);
            std::size_t is = 0, out_i = 0;
            for (std::size_t chunk = 0; chunk < 2; ++chunk) {
                const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32));
                const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32 + 16));
                for (int shift = 0; shift < 8; shift += 2) {
                    const __m128i ql = _mm_and_si128(_mm_srli_epi16(q_lo, shift), mask3);
                    const __m128i qh = _mm_and_si128(_mm_srli_epi16(q_hi, shift), mask3);
                    const __m256 dl0 = _mm256_set1_ps(d * float(scales[is] & 15));
                    const __m256 ml0 = _mm256_set1_ps(dmin * float(scales[is] >> 4));
                    ++is;
                    const float* v0 = x + b * 256 + out_i;
                    const __m256 w0 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(ql)), dl0, ml0);
                    const __m256 w1 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(ql, 8))), dl0, ml0);
                    s0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(v0), s0);
                    s1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(v0 + 8), s1);
                    out_i += 16;

                    const __m256 dl1 = _mm256_set1_ps(d * float(scales[is] & 15));
                    const __m256 ml1 = _mm256_set1_ps(dmin * float(scales[is] >> 4));
                    ++is;
                    const float* v1 = x + b * 256 + out_i;
                    const __m256 w2 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qh)), dl1, ml1);
                    const __m256 w3 = _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(qh, 8))), dl1, ml1);
                    s0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(v1), s0);
                    s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(v1 + 8), s1);
                    out_i += 16;
                }
            }
        }
        y[r] = sum8(_mm256_add_ps(s0, s1));
    }
    return true;
}

__attribute__((target("avx,sse4.2,ssse3")))
static bool gemv_q2_k_avx1(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
    constexpr std::size_t bytes = 84;
    if (cols % 256 || (cols / 256 && rows > std::numeric_limits<std::size_t>::max() / (cols / 256)) ||
        rows * (cols / 256) > std::numeric_limits<std::size_t>::max() / bytes) return false;
    if (rows && cols && (!a || !x || !y)) return false;
    const auto blocks = cols / 256;
    const __m128i mask3 = _mm_set1_epi8(3);
    for (std::size_t r = 0; r < rows; ++r) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = a + (r * blocks + b) * bytes;
            const auto* scales = p;
            const auto* qs = p + 16;
            const float d = fp16_to_fp32_avx1(p + 80);
            const float dmin = fp16_to_fp32_avx1(p + 82);
            std::size_t is = 0, out_i = 0;
            for (std::size_t chunk = 0; chunk < 2; ++chunk) {
                const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32));
                const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + chunk * 32 + 16));
                for (int shift = 0; shift < 8; shift += 2) {
                    const __m128i ql = _mm_and_si128(_mm_srli_epi16(q_lo, shift), mask3);
                    const __m128i qh = _mm_and_si128(_mm_srli_epi16(q_hi, shift), mask3);
                    const __m256 dl0 = _mm256_set1_ps(d * float(scales[is] & 15));
                    const __m256 ml0 = _mm256_set1_ps(dmin * float(scales[is] >> 4));
                    ++is;
                    const float* v0 = x + b * 256 + out_i;
                    const __m256 q0f = cvt8_i32_to_ps_avx1(_mm_cvtepu8_epi32(ql), _mm_cvtepu8_epi32(_mm_srli_si128(ql, 4)));
                    const __m256 q1f = cvt8_i32_to_ps_avx1(_mm_cvtepu8_epi32(_mm_srli_si128(ql, 8)), _mm_cvtepu8_epi32(_mm_srli_si128(ql, 12)));
                    s0 = macc_avx1(_mm256_sub_ps(_mm256_mul_ps(q0f, dl0), ml0), _mm256_loadu_ps(v0), s0);
                    s1 = macc_avx1(_mm256_sub_ps(_mm256_mul_ps(q1f, dl0), ml0), _mm256_loadu_ps(v0 + 8), s1);
                    out_i += 16;

                    const __m256 dl1 = _mm256_set1_ps(d * float(scales[is] & 15));
                    const __m256 ml1 = _mm256_set1_ps(dmin * float(scales[is] >> 4));
                    ++is;
                    const float* v1 = x + b * 256 + out_i;
                    const __m256 q2f = cvt8_i32_to_ps_avx1(_mm_cvtepu8_epi32(qh), _mm_cvtepu8_epi32(_mm_srli_si128(qh, 4)));
                    const __m256 q3f = cvt8_i32_to_ps_avx1(_mm_cvtepu8_epi32(_mm_srli_si128(qh, 8)), _mm_cvtepu8_epi32(_mm_srli_si128(qh, 12)));
                    s0 = macc_avx1(_mm256_sub_ps(_mm256_mul_ps(q2f, dl1), ml1), _mm256_loadu_ps(v1), s0);
                    s1 = macc_avx1(_mm256_sub_ps(_mm256_mul_ps(q3f, dl1), ml1), _mm256_loadu_ps(v1 + 8), s1);
                    out_i += 16;
                }
            }
        }
        y[r] = sum8_avx1(_mm256_add_ps(s0, s1));
    }
    return true;
}
#endif
bool gemv_q2_k(const std::uint8_t* a, const float* x, float* y, std::size_t rows, std::size_t cols) {
#ifdef ENGINE_QUANT_X86
    static const bool avx = has_avx2_fma();
    static const bool f16c = avx && cpu_features().f16c;
    static const bool avx1 = has_avx1_sse42();
    if (f16c) return gemv_q2_k_avx_f16c(a, x, y, rows, cols);
    if (avx) return gemv_q2_k_avx(a, x, y, rows, cols);
    if (avx1) return gemv_q2_k_avx1(a, x, y, rows, cols);
#endif
    return gemv_q2_k_scalar(a, x, y, rows, cols);
}
bool gemv_iq4_xs(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols){
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool f16c=avx && cpu_features().f16c;
    static const bool avx1=has_avx1_sse42();
    if(f16c)return gemv_iq4_xs_avx_f16c(a,x,y,rows,cols);
    if(avx)return gemv_iq4_xs_avx(a,x,y,rows,cols);
    if(avx1)return gemv_iq4_xs_avx1(a,x,y,rows,cols);
#endif
    return gemv_iq4_xs_scalar(a,x,y,rows,cols);
}
bool gemv_q3_k(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols){
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool f16c=avx && cpu_features().f16c;
    static const bool avx1=has_avx1_sse42();
    if(f16c)return gemv_q3_k_avx_f16c(a,x,y,rows,cols);
    if(avx)return gemv_q3_k_avx(a,x,y,rows,cols);
    if(avx1)return gemv_q3_k_avx1(a,x,y,rows,cols);
#endif
    return gemv_q3_k_scalar(a,x,y,rows,cols);
}
bool gemv_q5_k(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols){
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool f16c=avx && cpu_features().f16c;
    static const bool avx1=has_avx1_sse42();
    if(f16c)return gemv_k_avx_f16c<13>(a,x,y,rows,cols);
    if(avx)return gemv_k_avx<13>(a,x,y,rows,cols);
    if(avx1)return gemv_k_avx1<13>(a,x,y,rows,cols);
#endif
    return gemv_q5_k_scalar(a,x,y,rows,cols);
}
bool gemv_q6_k(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols){
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool f16c=avx && cpu_features().f16c;
    static const bool avx1=has_avx1_sse42();
    if(f16c)return gemv_k_avx_f16c<14>(a,x,y,rows,cols);
    if(avx)return gemv_k_avx<14>(a,x,y,rows,cols);
    if(avx1)return gemv_k_avx1<14>(a,x,y,rows,cols);
#endif
    return gemv_q6_k_scalar(a,x,y,rows,cols);
}
bool gemv_q4_0(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool f16c=avx && cpu_features().f16c;
    static const bool avx1=has_avx1_sse42();
    if(f16c) return gemv_avx_f16c<true>(a,x,y,rows,cols);
    if(avx) return gemv_avx<true>(a,x,y,rows,cols);
    if(avx1) return gemv_avx1<true>(a,x,y,rows,cols);
#endif
    return gemv_q4_0_scalar(a,x,y,rows,cols);
}
bool gemv_q8_0(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool f16c=avx && cpu_features().f16c;
    static const bool avx1=has_avx1_sse42();
    if(f16c) return gemv_avx_f16c<false>(a,x,y,rows,cols);
    if(avx) return gemv_avx<false>(a,x,y,rows,cols);
    if(avx1) return gemv_avx1<false>(a,x,y,rows,cols);
#endif
    return gemv_q8_0_scalar(a,x,y,rows,cols);
}
template<bool affine>
bool gemv2_q5(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    if(rows>std::numeric_limits<std::size_t>::max()/2 || cols>std::numeric_limits<std::size_t>::max()/2) return false;
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool f16c=avx && cpu_features().f16c;
    if(f16c) return gemv2_q5_avx_f16c<affine>(a,x,y,rows,cols);
    if(avx) return gemv2_q5_avx<affine>(a,x,y,rows,cols);
#endif
    auto fn=affine?gemv_q5_1_scalar:gemv_q5_0_scalar;
    if(!fn(a,x,y,rows,cols)) return false;
    return fn(a,cols?x+cols:x,rows?y+rows:y,rows,cols);
}
bool gemv2_q5_0(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) { return gemv2_q5<false>(a,x,y,rows,cols); }
bool gemv2_q5_1(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) { return gemv2_q5<true>(a,x,y,rows,cols); }
bool gemv_q5_0(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma(); if(avx) return gemv_q5_avx<false>(a,x,y,rows,cols);
#endif
    return gemv_q5_0_scalar(a,x,y,rows,cols);
}
bool gemv_q5_1(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma(); if(avx) return gemv_q5_avx<true>(a,x,y,rows,cols);
#endif
    return gemv_q5_1_scalar(a,x,y,rows,cols);
}
namespace {
enum class Q5Batch4Backend { Scalar, Avx2, Avx2F16c };
Q5Batch4Backend q5_batch4_backend() {
#ifdef ENGINE_QUANT_X86
    if(has_avx2_fma()) return cpu_features().f16c ? Q5Batch4Backend::Avx2F16c : Q5Batch4Backend::Avx2;
#endif
    return Q5Batch4Backend::Scalar;
}
}
const char* q5_batch4_backend_name() {
    switch(q5_batch4_backend()) {
        case Q5Batch4Backend::Avx2F16c: return "avx2-fma-f16c";
        case Q5Batch4Backend::Avx2: return "avx2-fma-software-fp16";
        default: return "scalar";
    }
}
template<bool affine>
bool gemm4_q5(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    if(rows>std::numeric_limits<std::size_t>::max()/4 || cols>std::numeric_limits<std::size_t>::max()/4) return false;
#ifdef ENGINE_QUANT_X86
    const auto backend=q5_batch4_backend();
    if(backend==Q5Batch4Backend::Avx2F16c)return gemm4_q5_avx_f16c<affine>(a,x,y,rows,cols);
    if(backend==Q5Batch4Backend::Avx2)return gemm4_q5_avx<affine>(a,x,y,rows,cols);
#endif
    auto fn=affine?gemv_q5_1_scalar:gemv_q5_0_scalar;
    for(std::size_t t=0;t<4;++t)if(!fn(a,cols?x+t*cols:x,rows?y+t*rows:y,rows,cols))return false;
    return true;
}
bool gemm4_q5_0(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols){return gemm4_q5<false>(a,x,y,rows,cols);}
bool gemm4_q5_1(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols){return gemm4_q5<true>(a,x,y,rows,cols);}
template<bool kquant>
bool gemm4_quant(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    if(rows>std::numeric_limits<std::size_t>::max()/4 || cols>std::numeric_limits<std::size_t>::max()/4) return false;
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma(); if(avx) return cpu_features().f16c ? gemm4_avx_f16c<kquant>(a,x,y,rows,cols) : gemm4_avx<kquant>(a,x,y,rows,cols);
#endif
    auto fn=kquant?gemv_q4_k_scalar:gemv_iq4_nl_scalar;
    for(std::size_t t=0;t<4;++t) if(!fn(a,cols?x+t*cols:x,rows?y+t*rows:y,rows,cols))return false;
    return true;
}
bool gemm4_iq4_nl(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) { return gemm4_quant<false>(a,x,y,rows,cols); }
bool gemm4_q4_k(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) { return gemm4_quant<true>(a,x,y,rows,cols); }
template<bool affine>
bool gemm8_q5(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    if(rows>std::numeric_limits<std::size_t>::max()/8 || cols>std::numeric_limits<std::size_t>::max()/8) return false;
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();if(avx)return gemm8_q5_avx<affine>(a,x,y,rows,cols);
#endif
    auto fn=affine?gemv_q5_1_scalar:gemv_q5_0_scalar;
    for(std::size_t t=0;t<8;++t)if(!fn(a,cols?x+t*cols:x,rows?y+t*rows:y,rows,cols))return false;
    return true;
}
bool gemm8_q5_0(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols){return gemm8_q5<false>(a,x,y,rows,cols);}
bool gemm8_q5_1(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols){return gemm8_q5<true>(a,x,y,rows,cols);}
template<bool kquant>
bool gemm8_quant(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    if(rows>std::numeric_limits<std::size_t>::max()/8 || cols>std::numeric_limits<std::size_t>::max()/8) return false;
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma(); if(avx) return gemm8_avx<kquant>(a,x,y,rows,cols);
#endif
    auto fn=kquant?gemv_q4_k_scalar:gemv_iq4_nl_scalar;
    for(std::size_t t=0;t<8;++t) if(!fn(a,cols?x+t*cols:x,rows?y+t*rows:y,rows,cols))return false;
    return true;
}
// Optional GEMV experiment with F16C block scales; regular runtime fallbacks.
bool gemv_fp32_f16c(std::uint32_t type,const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
#ifdef ENGINE_QUANT_X86
    static const bool can=has_avx2_fma() && cpu_features().f16c;
    if(can){switch(type){case 20:return gemv_iq4_avx_f16c(a,x,y,rows,cols);case 12:return gemv_q4_k_avx_f16c(a,x,y,rows,cols);case 6:return gemv_q5_avx_f16c<false>(a,x,y,rows,cols);case 7:return gemv_q5_avx_f16c<true>(a,x,y,rows,cols);default:break;}}
#endif
    switch(type){case 20:return gemv_iq4_nl(a,x,y,rows,cols);case 12:return gemv_q4_k(a,x,y,rows,cols);case 6:return gemv_q5_0(a,x,y,rows,cols);case 7:return gemv_q5_1(a,x,y,rows,cols);default:return false;}
}
// Optional prefill experiment. Falls back to the standard eight-token path.
bool gemm8_fp32_f16c(std::uint32_t type,const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
#ifdef ENGINE_QUANT_X86
    static const bool can=has_avx2_fma() && cpu_features().f16c;
    if(can) {switch(type){case 20:return gemm8_avx_f16c<false>(a,x,y,rows,cols);case 12:return gemm8_avx_f16c<true>(a,x,y,rows,cols);case 6:return gemm8_q5_avx_f16c<false>(a,x,y,rows,cols);case 7:return gemm8_q5_avx_f16c<true>(a,x,y,rows,cols);default:return false;}}
#endif
    switch(type){case 20:return gemm8_quant<false>(a,x,y,rows,cols);case 12:return gemm8_quant<true>(a,x,y,rows,cols);case 6:return gemm8_q5<false>(a,x,y,rows,cols);case 7:return gemm8_q5<true>(a,x,y,rows,cols);default:return false;}
}
bool gemm8_iq4_nl(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) { return gemm8_quant<false>(a,x,y,rows,cols); }
bool gemm8_q4_k(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) { return gemm8_quant<true>(a,x,y,rows,cols); }
bool gemv2_q4_k(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    if(rows>std::numeric_limits<std::size_t>::max()/2 || cols>std::numeric_limits<std::size_t>::max()/2) return false;
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma(); if(avx && cpu_features().f16c) return gemv2_q4_k_avx_f16c(a,x,y,rows,cols); if(avx) return gemv2_q4_k_avx(a,x,y,rows,cols);
#endif
    if(!gemv_q4_k_scalar(a,x,y,rows,cols)) return false;
    return gemv_q4_k_scalar(a,cols?x+cols:x,rows?y+rows:y,rows,cols);
}
bool gemv_q4_k(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool avx1=has_avx1_sse42();
    if(avx && cpu_features().f16c) return gemv_q4_k_avx_f16c(a,x,y,rows,cols);
    if(avx) return gemv_q4_k_avx(a,x,y,rows,cols);
    if(avx1) return gemv_q4_k_avx1(a,x,y,rows,cols);
#endif
    return gemv_q4_k_scalar(a,x,y,rows,cols);
}
bool gemv2_iq4_nl(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
    if(rows>std::numeric_limits<std::size_t>::max()/2 || cols>std::numeric_limits<std::size_t>::max()/2) return false;
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool f16c=avx && cpu_features().f16c;
    if(f16c) return gemv2_iq4_avx_f16c(a,x,y,rows,cols);
    if(avx) return gemv2_iq4_avx(a,x,y,rows,cols);
#endif
    if(!gemv_iq4_nl_scalar(a,x,y,rows,cols)) return false;
    return gemv_iq4_nl_scalar(a,cols ? x+cols : x,rows ? y+rows : y,rows,cols);
}
bool gemv_iq4_nl(const std::uint8_t* a,const float* x,float* y,std::size_t rows,std::size_t cols) {
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool f16c=avx && cpu_features().f16c;
    static const bool avx1=has_avx1_sse42();
    if(f16c) return gemv_iq4_avx_f16c(a,x,y,rows,cols);
    if(avx) return gemv_iq4_avx(a,x,y,rows,cols);
    if(avx1) return gemv_iq4_avx1(a,x,y,rows,cols);
#endif
    return gemv_iq4_nl_scalar(a,x,y,rows,cols);
}
const char* quant_backend_name() {
#ifdef ENGINE_QUANT_X86
    static const bool avx=has_avx2_fma();
    static const bool avx1=has_avx1_sse42();
    if(avx) return "avx2-fma";
    if(avx1) return "avx-sse4.2";
#endif
    return "scalar";
}

}

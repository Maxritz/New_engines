// x86-only benchmark: RUN-009 dynamic-token loop vs specialized kernels.
#include "engine/gguf.h"
#include "engine/quant.h"
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
using engine::cpu::Q8ActivationBlock;
using engine::cpu::fp16_to_fp32;
__attribute__((target("avx2,fma"))) static float sum8(__m256 x){alignas(32) float t[8];_mm256_store_ps(t,x);float sum=0;for(float v:t)sum+=v;return sum;}
__attribute__((target("avx2,fma"),always_inline)) inline __m256i dot_q8_lanes(__m256i w,const std::int8_t* in){auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in));return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w),_mm256_sign_epi8(v,w)),_mm256_set1_epi16(1));}
__attribute__((target("avx2,fma")))
void old_dynamic(std::uint32_t type,const std::uint8_t* weights,const Q8ActivationBlock* x,float* y,
                  std::size_t rows,std::size_t cols,std::size_t count) {
    const auto xb=cols/32;const auto rowbytes=type==12?(cols/256)*144:xb*(type==20?18:type==6?22:type==7?24:34);
    const auto mask=_mm_set1_epi8(15);
    const auto lut=_mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    for(std::size_t r=0;r<rows;++r)for(std::size_t t0=0;t0<count;t0+=std::min<std::size_t>(8,count-t0)) {
        const auto nt=std::min<std::size_t>(8,count-t0);__m256 sums[8];float offsets[8]={};
        for(std::size_t t=0;t<nt;++t)sums[t]=_mm256_setzero_ps();
        const auto* row=weights+r*rowbytes;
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
                scale=fp16_to_fp32(p)*sca;offset=-fp16_to_fp32(p+2)*min;
                auto lo=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+16+(g/2)*32));
                auto hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+32+(g/2)*32));
                if(g%2){lo=_mm_srli_epi16(lo,4);hi=_mm_srli_epi16(hi,4);}
                w=_mm256_set_m128i(_mm_and_si128(hi,mask),_mm_and_si128(lo,mask));
            }
            for(std::size_t t=0;t<nt;++t) {const auto& v=x[(t0+t)*xb+b];
                sums[t]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_q8_lanes(w,v.values)),_mm256_set1_ps(v.scale*scale),sums[t]);
                offsets[t]+=v.scale*offset*float(v.sum);}
        }
        for(std::size_t t=0;t<nt;++t)y[(t0+t)*rows+r]=sum8(sums[t])+offsets[t];
    }
}
int main(int argc,char**argv){if(argc!=2)return 2;__builtin_cpu_init();if(!__builtin_cpu_supports("avx2")||!__builtin_cpu_supports("fma"))return 2;
for(const char* name:{"blk.0.ffn_gate.weight","blk.0.ffn_down.weight","blk.0.attn_v.weight","blk.0.attn_output.weight"}){auto w=engine::gguf::read_tensor(argv[1],name,512ull<<20);const auto type=w.descriptor.type;size_t cols=w.descriptor.dimensions[0],rows=w.descriptor.dimensions[1],n=32;std::vector<float>x(n*cols),y(n*rows),ref;for(size_t i=0;i<x.size();++i)x[i]=std::sin(i*.013f);auto packed=engine::cpu::pack_q8_activations(x.data(),n,cols);
auto run=[&](int mode){if(mode)engine::cpu::gemm_q8_activations(type,w.bytes.data(),packed.data(),y.data(),rows,cols,n);else old_dynamic(type,w.bytes.data(),packed.data(),y.data(),rows,cols,n);};run(0);ref=y;run(1);double err=0;for(size_t i=0;i<y.size();++i)err=std::max(err,std::abs(double(y[i])-ref[i]));for(int i=0;i<2;++i){run(0);run(1);}std::vector<double> t[2];double checks[2]={};for(int r=0;r<13;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto a=std::chrono::steady_clock::now();for(int k=0;k<3;++k)run(mode);auto b=std::chrono::steady_clock::now();t[mode].push_back(std::chrono::duration<double,std::milli>(b-a).count()/3);checks[mode]+=y[r];}for(int mode=0;mode<2;++mode){auto v=t[mode];std::sort(v.begin(),v.end());std::cout<<"tensor="<<name<<" mode="<<(mode?"specialized":"dynamic")<<" median_ms="<<v[6]<<" samples=";for(auto a:t[mode])std::cout<<a<<',';std::cout<<" max_abs="<<err<<" checksum="<<checks[mode]<<'\n';}}}

// Optional research benchmark, linked against the pinned ggml reference:
// g++ -O3 -std=c++17 -Iinclude bench/ggml_q8_format_compare.cpp build/libengine_cpu.a build/libengine_gguf.a -L/path/to/ggml/bin -lggml-cpu -lggml-base -Wl,-rpath,/path/to/ggml/bin -pthread -o build/ggml_q8_format_compare
#include "engine/gguf.h"
#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
extern "C" {
void ggml_cpu_init(void);
void quantize_row_q8_0_ref(const float*,void*,std::int64_t);
void quantize_row_q8_K_ref(const float*,void*,std::int64_t);
void ggml_vec_dot_iq4_nl_q8_0_generic(int,float*,std::size_t,const void*,std::size_t,const void*,std::size_t,int);
void ggml_vec_dot_q4_K_q8_K_generic(int,float*,std::size_t,const void*,std::size_t,const void*,std::size_t,int);
}
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
static double med(std::vector<double> a){std::sort(a.begin(),a.end());return a[a.size()/2];}
int main(int argc,char**argv){if(argc!=2)return 2;try{ggml_cpu_init();
 for(const char* name:{"blk.0.ffn_gate.weight","blk.0.ffn_down.weight"}){
  auto w=engine::gguf::read_tensor(argv[1],name,512ull<<20);auto type=w.descriptor.type;if(type!=20&&type!=12)throw std::runtime_error("unexpected format");
  std::size_t cols=w.descriptor.dimensions[0],rows=w.descriptor.dimensions[1],n=32;
  std::size_t group=type==20?32:256,bytes=type==20?34:292,per=cols/group,rowbytes=type==20?(cols/32)*18:(cols/256)*144;
  std::vector<float>x(n*cols),current(n*rows),ggml(n*rows),fp(n*rows);for(std::size_t i=0;i<x.size();++i)x[i]=std::sin(float(i)*.013f);
  // Byte arrays are copied into these aligned words before calling ggml, whose
  // Q8_K structure contains a float. The adapter preserves its scale and qs.
  std::vector<std::uint32_t> storage((n*per*bytes+3)/4);auto* raw=reinterpret_cast<std::uint8_t*>(storage.data());
  std::vector<Q8ActivationBlock> adapted(n*(cols/32)), packed;
  auto reference_pack=[&]{std::fill(storage.begin(),storage.end(),0u);
   for(std::size_t t=0;t<n;++t){auto* dst=raw+t*per*bytes;
    if(type==20)quantize_row_q8_0_ref(x.data()+t*cols,dst,cols);else quantize_row_q8_K_ref(x.data()+t*cols,dst,cols);
   }
   for(std::size_t t=0;t<n;++t)for(std::size_t b=0;b<cols/32;++b){auto& out=adapted[t*(cols/32)+b];const auto* p=raw+t*per*bytes+(b/(group/32))*bytes;
    const std::uint8_t* q;if(type==20){out.scale=fp16_to_fp32(p);q=p+2;}else{std::memcpy(&out.scale,p,4);q=p+4+(b%8)*32;}
    out.sum=0;for(int j=0;j<32;++j){std::memcpy(&out.values[j],q+j,1);if(out.values[j]==-128)throw std::runtime_error("unsupported -128 activation");out.sum+=out.values[j];}out.affine_sum=out.scale*out.sum;
   }
  };
  auto dot=[&](const std::vector<Q8ActivationBlock>& p,std::vector<float>& out){if(!gemm_q8_activations(type,w.bytes.data(),p.data(),out.data(),rows,cols,n))throw std::runtime_error("gemm failed");};
  packed=pack_q8_activations(x.data(),n,cols);dot(packed,current);reference_pack();dot(adapted,ggml);
  for(std::size_t t=0;t<n;t+=8)if(!(type==20?gemm8_iq4_nl:gemm8_q4_k)(w.bytes.data(),x.data()+t*cols,fp.data()+t*rows,rows,cols))throw std::runtime_error("fp32 failed");
  double oracle=0,cur_max=0,ref_max=0,cur_mean=0,ref_mean=0;
  for(std::size_t t=0;t<n;++t)for(std::size_t r=0;r<rows;++r){float expected;
   const auto* q=raw+t*per*bytes;const auto* weight=w.bytes.data()+r*rowbytes;
   (type==20?ggml_vec_dot_iq4_nl_q8_0_generic:ggml_vec_dot_q4_K_q8_K_generic)(int(cols),&expected,0,weight,0,q,0,1);
   const auto i=t*rows+r;oracle=std::max(oracle,std::abs(double(expected)-ggml[i]));double e1=std::abs(double(fp[i])-current[i]),e2=std::abs(double(fp[i])-ggml[i]);cur_max=std::max(cur_max,e1);ref_max=std::max(ref_max,e2);cur_mean+=e1;ref_mean+=e2;
  }
  if(oracle>0.002){std::cerr<<"ggml dot mismatch "<<name<<" error="<<oracle<<"\n";return 1;}
  std::vector<double> times[4];double checksum=0;
  for(int r=0;r<7;++r)for(int j=0;j<4;++j){int mode=(r+j)%4;auto a=Clock::now();
   for(int k=0;k<2;++k){if(mode==0)packed=pack_q8_activations(x.data(),n,cols);if(mode==1){packed=pack_q8_activations(x.data(),n,cols);dot(packed,current);}if(mode==2)reference_pack();if(mode==3){reference_pack();dot(adapted,ggml);}}
   auto b=Clock::now();times[mode].push_back(std::chrono::duration<double,std::milli>(b-a).count()/2);checksum+=mode<2?packed[0].scale:adapted[0].scale;
  }
  std::cout<<"tensor="<<name<<" format="<<(type==20?"ggml-Q8_0":"ggml-Q8_K")<<" ggml_generic_oracle_max="<<oracle<<" current_vs_fp_max="<<cur_max<<" mean="<<cur_mean/(rows*n)<<" ggml_vs_fp_max="<<ref_max<<" mean="<<ref_mean/(rows*n)<<" checksum="<<checksum<<'\n';
  for(int i=0;i<4;++i){std::cout<<"mode="<<(i==0?"current-pack":i==1?"current-pack+dot":i==2?"ggml-reference-pack+adapter":"ggml-reference-pack+adapter+dot")<<" median_ms="<<med(times[i])<<" samples=";for(auto v:times[i])std::cout<<v<<',';std::cout<<'\n';}
 }
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

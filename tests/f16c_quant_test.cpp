#include "engine/quant.h"
#include "engine/cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
int main(){using namespace engine::cpu;std::mt19937 rng(13624);
 for(std::uint32_t type:{6u,7u,12u,20u})for(std::size_t rows:{1u,3u,8u})for(std::size_t blocks:{1u,3u,9u}){
  const std::size_t block=type==12?256:32,bytes=type==12?144:type==6?22:type==7?24:18,cols=blocks*block;
  std::vector<std::uint8_t> data(rows*blocks*bytes+1);auto* weights=data.data()+1;for(std::size_t i=0;i<rows*blocks*bytes;++i)weights[i]=std::uint8_t(rng());
  for(std::size_t i=0;i<rows*blocks;++i){auto* p=weights+i*bytes;p[0]=std::uint8_t(rng());p[1]=std::uint8_t((rng()%15)+0x20);if(type==7||type==12){p[2]=std::uint8_t(rng());p[3]=std::uint8_t((rng()%15)+0x20);}}
  std::vector<float>x(8*cols),a(8*rows),b(8*rows);for(auto& v:x)v=float(int(rng()%2001)-1000)/500.f;
  auto gemm=type==20?gemm8_iq4_nl:type==12?gemm8_q4_k:type==6?gemm8_q5_0:gemm8_q5_1;
  auto gemv=type==20?gemv_iq4_nl:type==12?gemv_q4_k:type==6?gemv_q5_0:gemv_q5_1;
  if((type==12 || type==20) && cpu_features().avx2 && cpu_features().fma && cpu_features().f16c){
   auto four=type==12?gemm4_q4_k:gemm4_iq4_nl;
   auto eight=type==12?gemm8_q4_k:gemm8_iq4_nl;
   if(!four(weights,x.data(),a.data(),rows,cols)||!eight(weights,x.data(),b.data(),rows,cols))return 1;
   for(std::size_t i=0;i<4*rows;++i)if(a[i]!=b[i]){std::cerr<<"gemm4 vs software-conversion gemm8 mismatch type="<<type<<" cols="<<cols<<'\n';return 1;}
  }
  if(!gemm(weights,x.data(),a.data(),rows,cols)||!gemm8_fp32_f16c(type,weights,x.data(),b.data(),rows,cols))return 1;
  for(std::size_t i=0;i<a.size();++i)if(a[i]!=b[i]){std::cerr<<"gemm mismatch type="<<type<<" cols="<<cols<<'\n';return 1;}
  if(!gemv(weights,x.data(),a.data(),rows,cols)||!gemv_fp32_f16c(type,weights,x.data(),b.data(),rows,cols))return 1;
  for(std::size_t i=0;i<rows;++i)if(a[i]!=b[i]){std::cerr<<"gemv mismatch type="<<type<<" cols="<<cols<<'\n';return 1;}
  if(type==12){for(std::size_t n:{1u,2u,3u,4u,7u,8u}){auto q=pack_ggml_q8_activations(x.data(),n,cols,true);if(!gemm_q8_activations(type,weights,q.data(),a.data(),rows,cols,n,false)||!gemm_q8_activations(type,weights,q.data(),b.data(),rows,cols,n,true))return 1;for(std::size_t i=0;i<n*rows;++i)if(a[i]!=b[i])return 1;}}

 }
 if(gemm8_fp32_f16c(999,nullptr,nullptr,nullptr,0,0)||gemv_fp32_f16c(999,nullptr,nullptr,nullptr,0,0))return 1;
 std::cout<<"F16C scale conversion kernel comparisons passed\n";
}

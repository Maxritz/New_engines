#include "engine/quant.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
int main(){using namespace engine::cpu;std::mt19937 rng(9123);
 for(std::uint32_t type:{20u,12u})for(std::size_t rows:{1u,2u,3u,7u,8u,17u})for(std::size_t blocks:{1u,3u,9u}){
  std::size_t cols=blocks*(type==20?32:256),bs=type==20?18:144;
  std::vector<std::uint8_t> w(rows*blocks*bs);for(auto&v:w)v=std::uint8_t(rng());
  for(std::size_t i=0;i<rows*blocks;++i){auto*p=w.data()+i*bs;p[0]=0;p[1]=0x30;if(type==12){p[2]=0;p[3]=0x28;}}
  std::vector<float>x(cols*4),a(rows*4),b(rows*4);for(auto&v:x)v=float(int(rng()%2001)-1000)/400.f;
  if(!gemm4_fp32_rows2(type,w.data(),x.data(),a.data(),rows,cols))return 1;
  for(int t=0;t<4;++t)if(!(type==20?gemv_iq4_nl_scalar:gemv_q4_k_scalar)(w.data(),x.data()+t*cols,b.data()+t*rows,rows,cols))return 1;
  for(std::size_t i=0;i<a.size();++i)if(std::abs(a[i]-b[i])>0.01f+std::abs(b[i])*0.00005f){std::cerr<<"rows2 mismatch type="<<type<<" rows="<<rows<<" cols="<<cols<<" a="<<a[i]<<" b="<<b[i]<<'\n';return 1;}
 }
 float out[4]={1,1,1,1};if(gemm4_fp32_rows2(20,nullptr,nullptr,out,1,31)||out[0]!=1)return 1;
 if(!gemm4_fp32_rows2(20,nullptr,nullptr,out,1,0)||out[0]!=0||out[3]!=0)return 1;
 std::cout<<"rows2 randomized scalar comparisons passed\n";
}

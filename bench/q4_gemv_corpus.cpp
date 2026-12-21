// Emits a deterministic binary corpus of one- and two-token Q4_K GEMV
// results for bytewise baseline/candidate comparison; redirect stdout to a file.
#include "engine/quant.h"
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
int main() {
 using namespace engine::cpu;std::mt19937 g(3912);
 const std::uint16_t scales[]={0,0x8000,1,0x03ff,0x0400,0x3800,0xbc00,0x3c00};
 for(std::size_t rows:{1u,3u,8u,96u})for(std::size_t blocks:{1u,3u,4u,9u})for(int sample=0;sample<5;++sample){
  const auto cols=blocks*256;std::vector<std::uint8_t> storage(rows*blocks*144+1);auto*w=storage.data()+1;
  for(std::size_t i=0;i<rows*blocks*144;++i)w[i]=std::uint8_t(g());
  for(std::size_t i=0;i<rows*blocks;++i){auto*p=w+i*144;auto a=scales[(i+sample)%8],b=scales[(i+sample+3)%8];p[0]=a&255;p[1]=a>>8;p[2]=b&255;p[3]=b>>8;}
  std::vector<float>x(cols*2),y(rows*2),z(rows*2);for(auto& v:x)v=float(int(g()%2001)-1000)/503.f;
  if(!gemv2_q4_k(w,x.data(),y.data(),rows,cols)||!gemv_q4_k(w,x.data(),z.data(),rows,cols)||!gemv_q4_k(w,x.data()+cols,z.data()+rows,rows,cols))return 2;
  if(std::fwrite(y.data(),sizeof(float),y.size(),stdout)!=y.size()||std::fwrite(z.data(),sizeof(float),z.size(),stdout)!=z.size())return 3;
 }
}

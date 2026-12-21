// Offline, correctness-gated comparison of Q4_K 8-token projection variants.
// Reports a per-shape recommendation only; it never mutates production dispatch.
#include "engine/cpu.h"
#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
using Clock=std::chrono::steady_clock;
struct Sample {std::vector<std::uint8_t> w;std::vector<float> x;};
int main(){try {
 const auto& cpu=cpu_features();std::cout<<"cpu="<<backend_name()<<" avx2="<<cpu.avx2<<" fma="<<cpu.fma<<" f16c="<<cpu.f16c<<" threads=1 type=Q4_K batch=8\n";
 for(std::size_t rows:{32u,96u})for(std::size_t cols:{256u,1024u}){
  std::mt19937 rng(unsigned(4921+rows+cols));std::vector<Sample> corpus(12);
  for(auto& s:corpus){s.w.resize(rows*(cols/256)*144+1);for(auto& b:s.w)b=std::uint8_t(rng());
   for(std::size_t k=0;k<rows*(cols/256);++k){auto* p=s.w.data()+1+k*144;p[0]=std::uint8_t(rng());p[1]=std::uint8_t(0x20+rng()%15);p[2]=std::uint8_t(rng());p[3]=std::uint8_t(0x20+rng()%15);}
   s.x.resize(8*cols);for(auto& x:s.x)x=float(int(rng()%2001)-1000)/503.f;}
  std::vector<float> ref(8*rows),out(8*rows);bool compatible=cpu.avx2 && cpu.fma && cpu.f16c,correct=compatible;
  for(const auto& s:corpus){if(!gemm8_q4_k(s.w.data()+1,s.x.data(),ref.data(),rows,cols))throw std::runtime_error("reference failed");
   if(compatible && (!gemm8_fp32_f16c(12,s.w.data()+1,s.x.data(),out.data(),rows,cols) || std::memcmp(ref.data(),out.data(),ref.size()*sizeof(float))))correct=false;}
  std::cout<<"rows="<<rows<<" cols="<<cols<<" samples="<<corpus.size()<<" candidate_compatible="<<compatible<<" bitwise_gate="<<correct;
  if(correct){
   double times[2][7]={};volatile float sink=0;
   for(int r=0;r<8;++r)for(int j=0;j<2;++j){const int candidate=(r+j)%2;auto start=Clock::now();
    for(int it=0;it<36;++it){const auto& s=corpus[it%corpus.size()];bool ok=candidate?gemm8_fp32_f16c(12,s.w.data()+1,s.x.data(),out.data(),rows,cols):gemm8_q4_k(s.w.data()+1,s.x.data(),out.data(),rows,cols);if(!ok)throw std::runtime_error("kernel failed");sink+=out[it%out.size()];}
    if(r)times[candidate][r-1]=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/36.;}
   std::sort(times[0],times[0]+7);std::sort(times[1],times[1]+7);
   std::cout<<" default_us="<<times[0][3]<<" f16c_us="<<times[1][3]<<" selected="<<(times[1][3]<times[0][3]?"f16c":"default")<<" sink="<<sink;
  } else std::cout<<" selected=default";
  std::cout<<'\n';
 }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

// Real-tensor paired benchmark: FP32 activations, one 4-token tile vs 4 GEMVs.
#include "engine/gguf.h"
#include "engine/tensor.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char** argv){try{
 if(argc!=2){std::cerr<<"usage: q8_q6_batch_ab Tiny-LLM.gguf\n";return 2;}
 for(const char* name:{"output.weight","blk.0.ffn_down.weight"}){
  auto data=engine::gguf::read_tensor(argv[1],name,512ull<<20);engine::cpu::Matrix m(std::move(data));
  const auto rows=m.rows(),cols=m.cols();constexpr int tokens=4,rounds=20,iterations=4;
  std::vector<float>x(cols*tokens),single(rows*tokens),batch(rows*tokens);for(std::size_t i=0;i<x.size();++i)x[i]=std::sin(float(i)*.013f);
  auto run=[&](bool batched){if(batched)m.multiply_batch(x.data(),batch.data(),tokens);else for(int t=0;t<tokens;++t)m.multiply(x.data()+t*cols,single.data()+t*rows);};
  run(false);run(true);double maxerr=0;for(std::size_t i=0;i<batch.size();++i){const double d=std::abs(double(batch[i])-single[i]);maxerr=std::max(maxerr,d);if(!std::isfinite(batch[i]) || d>0.001+0.0002*std::abs(double(single[i])))throw std::runtime_error("kernel parity failed");}
  for(int i=0;i<2;++i){run(false);run(true);}std::vector<double>a,b;double checksum=0;
  for(int r=0;r<rounds;++r)for(int j=0;j<2;++j){bool batched=(r+j)%2;auto start=std::chrono::steady_clock::now();for(int i=0;i<iterations;++i)run(batched);auto end=std::chrono::steady_clock::now();double ms=std::chrono::duration<double,std::milli>(end-start).count()/iterations;(batched?b:a).push_back(ms);checksum+=(batched?batch:single)[(r*53)%batch.size()];}
  auto med=[](std::vector<double> x){std::sort(x.begin(),x.end());return (x[x.size()/2-1]+x[x.size()/2])/2;};
  std::cout<<"tensor="<<name<<" type="<<m.type()<<" rows="<<rows<<" cols="<<cols<<" tokens=4 rounds="<<rounds<<" gemv_median_ms="<<med(a)<<" gemm4_median_ms="<<med(b)<<" max_abs="<<maxerr<<" checksum="<<checksum<<" gemv_samples=";
  for(auto v:a)std::cout<<v<<',';std::cout<<" gemm_samples=";for(auto v:b)std::cout<<v<<',';std::cout<<'\n';
 }
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

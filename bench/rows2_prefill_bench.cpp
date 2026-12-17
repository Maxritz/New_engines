#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
static double median(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
int main(int argc,char**argv){if(argc!=2)return 2;try{
 for(const auto* name:{"blk.0.ffn_gate.weight","blk.0.ffn_down.weight"}){
  auto w=engine::gguf::read_tensor(argv[1],name,512ull<<20);auto type=w.descriptor.type;std::size_t rows=w.descriptor.dimensions[1],cols=w.descriptor.dimensions[0];
  if(type!=20 && type!=12)continue;
  std::vector<float> x(cols*32),y(rows*32),reference(rows*32);for(std::size_t i=0;i<x.size();++i)x[i]=std::sin(float(i)*.013f);
  auto run=[&](bool tiled){for(std::size_t t=0;t<32;t+=tiled?4:8){bool ok=tiled?gemm4_fp32_rows2(type,w.bytes.data(),x.data()+t*cols,y.data()+t*rows,rows,cols):(type==20?gemm8_iq4_nl:gemm8_q4_k)(w.bytes.data(),x.data()+t*cols,y.data()+t*rows,rows,cols);if(!ok)throw std::runtime_error("gemm");}};
  run(false);reference=y;run(true);double error=0;for(std::size_t i=0;i<y.size();++i)error=std::max(error,std::abs(double(reference[i])-y[i]));if(error>0.002)throw std::runtime_error("kernel error");
  std::vector<double> times[2];for(int r=0;r<9;++r)for(int j=0;j<2;++j){int m=(r+j)%2;auto a=Clock::now();for(int k=0;k<3;++k)run(m);auto b=Clock::now();times[m].push_back(ms(a,b)/3);}
  for(int m=0;m<2;++m){std::cout<<"kernel="<<name<<" rows2="<<m<<" median_ms="<<median(times[m])<<" max_abs="<<error<<" samples=";for(auto t:times[m])std::cout<<t<<',';std::cout<<'\n';}
 }
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

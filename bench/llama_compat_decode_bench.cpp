// Same 16-token forced workload as moe_single_decode_bench, but llama.cpp backend.
#include "engine/llama_compat.h"
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char** argv){
 try{
  if(argc!=3){std::cerr<<"usage: llama_compat_decode_bench MODEL OUTPUT_LOGITS\n";return 2;}
  engine::LlamaCompatOptions o;o.context=128;o.batch=128;o.threads=2;
  engine::LlamaCompat m(argv[1],o);
  for(int round=0;round<7;++round){
   m.reset();std::vector<std::vector<float>> logits;logits.reserve(16);
   const auto start=std::chrono::steady_clock::now();
   for(int t=0;t<16;++t)logits.push_back(m.decode(1+(t*131+23)%(m.vocab_size()-1)));
   const auto end=std::chrono::steady_clock::now();
   if(!round){std::ofstream f(argv[2],std::ios::binary);if(!f)throw std::runtime_error("cannot open output");for(const auto& x:logits)f.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(float));if(!f)throw std::runtime_error("cannot write output");}
   else std::cout<<"round="<<round<<" decode_ms="<<std::chrono::duration<double,std::milli>(end-start).count()<<'\n';
  }
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}

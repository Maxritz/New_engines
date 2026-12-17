#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
int main(int argc,char**argv){if(argc!=2)return 2;
 for(int threads:{1,2}){
  engine::cpu::LlamaModel a(argv[1],64,512ull<<20),b(argv[1],64,512ull<<20);for(auto*m:{&a,&b}){m->set_threads(threads);m->set_fused_ffn(true);m->set_fused_qkv(true);m->set_decode_ffn_parallel(true);}auto pack_start=std::chrono::steady_clock::now();if(!b.set_packed_q8_head(true)){std::cerr<<"unsupported packed Q8 head\n";return 2;}auto pack_end=std::chrono::steady_clock::now();double pack_ms=std::chrono::duration<double,std::milli>(pack_end-pack_start).count();
  std::vector<int32_t> prefix(16),tokens(16);for(size_t i=0;i<16;++i){prefix[i]=1+(i*97+17)%(a.vocab_size()-1);tokens[i]=1+(i*53+271)%(a.vocab_size()-1);}
  auto run=[&](int mode){auto&m=mode?b:a;m.reset();m.prefill(prefix);auto start=std::chrono::steady_clock::now();std::vector<float> out;for(auto id:tokens)out=m.decode(id);auto end=std::chrono::steady_clock::now();return std::make_pair(out,std::chrono::duration<double,std::milli>(end-start).count());};
  auto ref=run(0).first,test=run(1).first;double err=0;for(size_t i=0;i<ref.size();++i)err=std::max(err,std::abs(double(ref[i])-test[i]));for(int j=0;j<2;++j){run(0);run(1);}std::vector<double> t[2];double checks[2]={};for(int r=0;r<12;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto v=run(mode);t[mode].push_back(v.second);checks[mode]+=v.first[r];}
  for(int mode=0;mode<2;++mode){auto sorted=t[mode];std::sort(sorted.begin(),sorted.end());std::cout<<"threads="<<threads<<" packed="<<mode<<" median_ms="<<(sorted[5]+sorted[6])/2<<" samples=";for(auto v:t[mode])std::cout<<v<<',';std::cout<<" max_abs="<<err<<" pack_ms="<<(mode?pack_ms:0)<<" extra_bytes="<<(mode?b.packed_q8_head_bytes():0)<<" checksum="<<checks[mode]<<'\n';}
 }
}

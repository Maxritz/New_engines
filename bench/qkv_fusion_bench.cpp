#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
int main(int argc,char**argv){if(argc!=2){std::cerr<<"usage: qkv_fusion_bench MODEL.gguf\n";return 2;}
 for(bool q8:{false,true}){
  engine::cpu::LlamaModel a(argv[1],64,512ull<<20),b(argv[1],64,512ull<<20);for(auto* m:{&a,&b}){m->set_threads(2);m->set_fused_ffn(true);m->set_q8_activations(q8);}b.set_fused_qkv(true);
  std::vector<int32_t> ids(32);for(size_t i=0;i<ids.size();++i)ids[i]=1+(i*97+17)%(a.vocab_size()-1);
  auto run=[&](int mode){auto& m=mode?b:a;m.reset();return m.prefill(ids);};
  auto ref=run(0),test=run(1);double max=0;for(size_t i=0;i<ref.size();++i)max=std::max(max,std::abs(double(ref[i])-test[i]));
  for(int i=0;i<2;++i){run(0);run(1);}std::vector<double> samples[2];double checks[2]={};
  for(int r=0;r<10;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto start=std::chrono::steady_clock::now();auto logits=run(mode);auto end=std::chrono::steady_clock::now();samples[mode].push_back(std::chrono::duration<double,std::milli>(end-start).count());checks[mode]+=logits[r];}
  for(int i=0;i<2;++i){auto s=samples[i];std::sort(s.begin(),s.end());std::cout<<"q8="<<q8<<" fused_qkv="<<i<<" median_ms="<<(s[4]+s[5])/2<<" samples=";for(auto t:samples[i])std::cout<<t<<',';std::cout<<" max_abs="<<max<<" checksum="<<checks[i]<<'\n';}
 }
}

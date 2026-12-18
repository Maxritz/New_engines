// One-factor scheduling ablations; not an exhaustive flag-combination audit.
#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::invalid_argument("usage: flag_ablation MODEL.gguf");
 LlamaModel m(argv[1],128,512ull<<20);m.set_threads(2);
 const std::vector<std::string> flags={"fused_ffn","fused_qkv","short_prefill_parallel","decode_ffn_parallel"};
 for(const auto& flag:flags)for(int workload=0;workload<3;++workload){
  auto reset_flags=[&](bool enable){m.reset();m.set_fused_ffn(flag=="short_prefill_parallel" || (flag=="fused_ffn" && enable));m.set_fused_qkv(flag=="fused_qkv" && enable);m.set_short_prefill_parallel(flag=="short_prefill_parallel" && enable);m.set_decode_ffn_parallel(flag=="decode_ffn_parallel" && enable);};
  auto run=[&](){std::vector<std::int32_t> ids(workload==0?8:workload==1?32:1);for(std::size_t i=0;i<ids.size();++i)ids[i]=1+(i*131+17)%(m.vocab_size()-1);auto out=m.prefill(ids);if(workload==2)for(int i=0;i<8;++i)out=m.decode(1+(i*71+23)%(m.vocab_size()-1));return out;};
  reset_flags(false);auto ref=run();reset_flags(true);auto test=run();double err=0;for(std::size_t j=0;j<ref.size();++j)err=std::max(err,double(std::abs(ref[j]-test[j])));if(!std::isfinite(err) || err>0.001)throw std::runtime_error("logit tolerance failed");
  std::vector<double> times[2];for(int r=0;r<5;++r)for(int j=0;j<2;++j){bool enabled=(r+j)%2;reset_flags(enabled);auto a=Clock::now();auto out=run();auto b=Clock::now();if(out.size()!=ref.size())throw std::runtime_error("output size");times[enabled].push_back(std::chrono::duration<double,std::milli>(b-a).count());}
  auto median=[](std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];};
  std::cout<<"flag="<<flag<<" workload="<<(workload==0?"prefill8":workload==1?"prefill32":"prefill1_decode8")<<" baseline_ms="<<median(times[0])<<" candidate_ms="<<median(times[1])<<" max_logit_abs="<<err<<" baseline_samples=";for(auto x:times[0])std::cout<<x<<',';std::cout<<" candidate_samples=";for(auto x:times[1])std::cout<<x<<',';std::cout<<'\n';
 }
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){if(argc!=2)return 2;try{
 for(bool q8:{false,true}) for(int n:{7,8,9,16,32}){
  LlamaModel a(argv[1],128,512ull<<20),b(argv[1],128,512ull<<20);
  for(auto*m:{&a,&b}){m->set_threads(2);m->set_fused_ffn(true);m->set_fused_qkv(true);m->set_decode_ffn_parallel(true);m->set_packed_q8_head(true);m->set_q8_activations(q8);}b.set_short_prefill_parallel(true);
  std::vector<int32_t> prefix(n),initial={11,42,19},tokens(16);for(int i=0;i<n;++i)prefix[i]=1+(i*97+17)%(a.vocab_size()-1);for(int i=0;i<16;++i)tokens[i]=1+(i*53+271)%(a.vocab_size()-1);
  double error=0;auto cmp=[&](const std::vector<float>&x,const std::vector<float>&y){if(x.size()!=y.size())throw std::runtime_error("size");for(size_t i=0;i<x.size();++i)error=std::max(error,std::abs(double(x[i])-y[i]));};
  cmp(a.prefill(initial,false),b.prefill(initial,false));cmp(a.prefill(prefix),b.prefill(prefix));for(auto id:tokens)cmp(a.decode(id),b.decode(id));if(error>1e-5)throw std::runtime_error("logit mismatch");
  std::vector<double> p[2],d[2];for(int r=0;r<12;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto&m=mode?b:a;m.reset();auto start=Clock::now();auto x=m.prefill(prefix);auto mid=Clock::now();for(auto id:tokens)x=m.decode(id);auto end=Clock::now();p[mode].push_back(std::chrono::duration<double,std::milli>(mid-start).count());d[mode].push_back(std::chrono::duration<double,std::milli>(end-mid).count());}
  for(int mode=0;mode<2;++mode)for(int phase=0;phase<2;++phase){auto v=phase?d[mode]:p[mode],z=v;std::sort(z.begin(),z.end());std::cout<<"q8="<<q8<<" n="<<n<<" mode="<<mode<<" phase="<<(phase?"decode16":"prefill")<<" median_ms="<<(z[5]+z[6])/2<<" max_abs="<<error<<" samples=";for(auto t:v)std::cout<<t<<',';std::cout<<'\n';}
 }
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

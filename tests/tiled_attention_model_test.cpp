// Real model parity gate for causal online attention and subsequent decode.
#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
int main(int argc,char**argv){
 try{
  if(argc!=2){std::cerr<<"usage: tiled_attention_model_test MODEL\n";return 2;}
  LlamaModel reference(argv[1],256,512ull<<20),tiled(argv[1],256,512ull<<20);
  reference.set_threads(2);tiled.set_threads(2);tiled.set_prefill_attention(PrefillAttention::TiledOnline);
  double worst=0;std::size_t count=0;
  auto check=[&](const std::vector<float>& a,const std::vector<float>& b){
    if(a.size()!=b.size())throw std::runtime_error("logit size mismatch");
    for(std::size_t i=0;i<a.size();++i){const double d=std::abs(double(a[i])-b[i]);worst=std::max(worst,d);++count;
      if(!std::isfinite(a[i])||!std::isfinite(b[i])||d>0.0005+0.0002*std::abs(a[i]))throw std::runtime_error("attention parity failure");}
  };
  for(int prefix:{0,7})for(int n:{15,16,33,128}){
    reference.reset();tiled.reset();for(int i=0;i<prefix;++i)check(reference.decode(1+(i*29+3)%(reference.vocab_size()-1)),tiled.decode(1+(i*29+3)%(tiled.vocab_size()-1)));
    std::vector<std::int32_t> ids(n);for(int i=0;i<n;++i)ids[i]=1+(i*97+17)%(reference.vocab_size()-1);
    check(reference.prefill_all_logits(ids),tiled.prefill_all_logits(ids));
    for(int i=0;i<8;++i){const int token=1+(i*131+23)%(reference.vocab_size()-1);check(reference.decode(token),tiled.decode(token));}
  }
  std::cout<<"values="<<count<<" max_abs="<<worst<<" atol=0.0005 rtol=0.0002\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}

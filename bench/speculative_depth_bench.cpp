// Real two-model end-to-end speculative step vs target-only decode. No loading
// or common-prefix prefill timed. Plain softmax; different random draws.
#include "engine/speculative.h"
#include "engine/gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
static int sample(const std::vector<float>& z,std::mt19937_64& r){auto m=*std::max_element(z.begin(),z.end());std::vector<double> p(z.size());double total=0;for(std::size_t i=0;i<z.size();++i){p[i]=std::exp(double(z[i])-m);total+=p[i];}auto threshold=std::uniform_real_distribution<double>(0,total)(r);double c=0;for(std::size_t i=0;i<p.size();++i){c+=p[i];if(threshold<c)return i;}return p.size()-1;}
int main(int argc,char**argv){try{if(argc!=3)throw std::invalid_argument("usage: speculative_depth_bench TARGET DRAFT");
 auto tok=[](const char*p){return engine::gguf::read_string_array(p,"tokenizer.ggml.tokens",1000000,256ull<<20);};if(tok(argv[1])!=tok(argv[2]) || engine::gguf::read_float_array(argv[1],"tokenizer.ggml.scores",1000000)!=engine::gguf::read_float_array(argv[2],"tokenizer.ggml.scores",1000000) || engine::gguf::read_int32_array(argv[1],"tokenizer.ggml.token_type",1000000)!=engine::gguf::read_int32_array(argv[2],"tokenizer.ggml.token_type",1000000))throw std::runtime_error("incompatible tokenizers");
 LlamaModel target(argv[1],32,512ull<<20),draft(argv[2],32,512ull<<20);target.set_threads(2);draft.set_threads(2);std::mt19937_64 rng(566);std::size_t checksum=0;
 for(int round=0;round<5;++round)for(int j=0;j<2;++j){int mode=(round+j)%2;double elapsed=0;std::size_t tokens=0,accepted=0;
  for(int i=0;i<30;++i){target.reset();draft.reset();auto p=target.prefill({23}),q=draft.prefill({23});auto start=Clock::now();
   if(mode){auto out=speculative_depth_step(target,draft,p,q,3,{},rng);tokens+=out.tokens.size();accepted+=out.accepted;for(auto t:out.tokens)checksum+=t;}
   else for(int k=0;k<4;++k){auto t=sample(p,rng);p=target.decode(t);++tokens;checksum+=t;}
   elapsed+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
  }
  if(round)std::cout<<"round="<<round<<" mode="<<(mode?"speculative":"target_only")<<" tokens="<<tokens<<" accepted="<<accepted<<" total_ms="<<elapsed<<" ms_per_token="<<elapsed/tokens<<'\n';
 }std::cout<<"checksum="<<checksum<<'\n';
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

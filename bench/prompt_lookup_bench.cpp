// Greedy complete generation (prefix/model load excluded), synthetic or real model.
#include "engine/prompt_lookup.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace engine::cpu;
int main(int argc,char**argv){try{
 if(argc!=3)throw std::invalid_argument("usage: prompt_lookup_bench MODEL target|serial|batch|adaptive");
 const std::string mode=argv[2];if(mode!="target" && mode!="serial" && mode!="batch" && mode!="adaptive")return 2;
 LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);std::vector<std::int32_t> prefix(128);
 for(std::size_t i=0;i<prefix.size();++i)prefix[i]=std::int32_t(1+i%8);
 for(int round=0;round<9;++round){m.reset();auto logits=m.prefill(prefix);auto history=prefix;std::vector<std::int32_t> tokens;
  PromptLookupOptions o;o.max_draft=8;o.batched_verify=mode=="batch"||mode=="adaptive";PromptLookupGovernor g(8);
  PromptLookupResult result;auto start=std::chrono::steady_clock::now();
  if(mode=="target"){for(int i=0;i<32;++i){auto token=std::int32_t(std::max_element(logits.begin(),logits.end())-logits.begin());tokens.push_back(token);logits=m.decode(token);}}
  else {result=prompt_lookup_generate(m,history,logits,32,{},o,mode=="adaptive"?&g:nullptr);tokens=result.tokens;}
  auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  std::uint64_t token_hash=14695981039346656037ull,logit_hash=token_hash;for(auto v:tokens){token_hash^=std::uint32_t(v);token_hash*=1099511628211ull;}
  for(auto v:logits){std::uint32_t bits;std::memcpy(&bits,&v,4);logit_hash^=bits;logit_hash*=1099511628211ull;}
  if(round)std::cout<<"round="<<round<<" mode="<<mode<<" ms="<<elapsed<<" tokens="<<tokens.size()<<" token_fnv="<<token_hash<<" final_logits_fnv="<<logit_hash<<" proposed="<<result.proposed<<" accepted="<<result.accepted<<" steps="<<result.steps<<" verifier_calls="<<result.verification_calls<<'\n';
 }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

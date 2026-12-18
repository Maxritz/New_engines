// Single-stream depth-4 target-only greedy verification vs sequential target.
// Draft creation is excluded. High acceptance is deliberately forced; this is
// not an end-to-end speculative-decoding speed or quality benchmark.
#include "engine/speculative.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
using Clock=std::chrono::steady_clock;
static std::int32_t argmax(const std::vector<float>& x){return std::int32_t(std::max_element(x.begin(),x.end())-x.begin());}
int main(int argc,char**argv){try{
 if(argc!=2)throw std::invalid_argument("usage: batched_greedy_verify_bench MODEL.gguf");
 LlamaModel m(argv[1],64,512ull<<20);m.set_threads(2);auto seed=m.decode(23);auto cur=seed;std::vector<std::int32_t> draft;
 for(int i=0;i<4;++i){auto t=argmax(cur);draft.push_back(t);cur=m.decode(t);}const auto expected=cur;
 for(int round=0;round<6;++round)for(int j=0;j<2;++j){bool batch=(round+j)%2;m.reset();seed=m.decode(23);auto start=Clock::now();std::vector<float> out;
  if(batch){auto r=verify_greedy_draft_batched(m,draft,seed);if(r.accepted!=draft.size())throw std::runtime_error("batched argmax diverged");out=std::move(r.next_logits);}
  else{out=seed;for(auto token:draft){if(argmax(out)!=token)throw std::runtime_error("serial argmax diverged");out=m.decode(token);}}
  auto end=Clock::now();double maxerr=0;for(std::size_t k=0;k<out.size();++k)maxerr=std::max(maxerr,double(std::abs(out[k]-expected[k])));
  if(maxerr>0.0005)throw std::runtime_error("target-logit error");
  if(round)std::cout<<"round="<<round<<" mode="<<(batch?"batched":"serial")<<" ms="<<std::chrono::duration<double,std::milli>(end-start).count()<<" max_abs="<<maxerr<<" accepted=4\n";
 }
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

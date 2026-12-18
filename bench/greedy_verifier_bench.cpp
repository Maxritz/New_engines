// Compares a serial-depth draft verifier with regular batched greedy decode.
// No drafter is timed; this cannot establish speculative-generation speedup.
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
static std::int32_t argmax(const std::vector<float>& v){return std::int32_t(std::max_element(v.begin(),v.end())-v.begin());}
int main(int argc,char** argv) {
 if(argc!=2){std::cerr<<"usage: greedy_verifier_bench MODEL.gguf\n";return 2;}
 try {
  LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);if(!m.set_packed_q8_head(true))throw std::runtime_error("packed head unavailable");
  constexpr int streams=4,depth=8,rounds=12;
  for(int i=0;i<streams;++i)m.create_sequence(i);
  auto reset=[&](){for(int i=0;i<streams;++i)m.reset_sequence(i);std::vector<SequenceToken> b;for(int i=0;i<streams;++i)b.push_back({std::uint64_t(i),std::int32_t(i+1)});return m.decode_sequences(b);};
  auto initial=reset();auto current=initial;std::vector<std::vector<std::int32_t>> tokens(streams);
  for(int t=0;t<depth;++t){std::vector<SequenceToken> b;for(int i=0;i<streams;++i){auto tok=argmax(current[i]);tokens[i].push_back(tok);b.push_back({std::uint64_t(i),tok});}current=m.decode_sequences(b);}
  const auto expected=current;
  for(int r=0;r<rounds;++r)for(int z=0;z<2;++z){
   bool verify=(r+z)%2;auto seed=reset();std::vector<GreedyDraft> drafts;for(int i=0;i<streams;++i)drafts.push_back({std::uint64_t(i),tokens[i],seed[i]});
   auto start=Clock::now();std::vector<std::vector<float>> result;
   if(verify){auto out=verify_greedy_drafts(m,drafts);for(auto& x:out){if(x.accepted!=depth)throw std::runtime_error("unexpected rejection");result.push_back(std::move(x.next_logits));}}
   else {result=seed;for(int t=0;t<depth;++t){std::vector<SequenceToken> b;for(int i=0;i<streams;++i){auto tok=argmax(result[i]);if(tok!=tokens[i][t])throw std::runtime_error("token mismatch");b.push_back({std::uint64_t(i),tok});}result=m.decode_sequences(b);}}
   auto stop=Clock::now();if(result!=expected)throw std::runtime_error("logits mismatch");
   if(r)std::cout<<"round="<<r<<" mode="<<(verify?"verify":"batched-greedy")<<" ms="<<std::chrono::duration<double,std::milli>(stop-start).count()<<'\n';
  }
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

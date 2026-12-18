// Single-sequence target causal-prefill + verifier benchmark. Proposals are
// synthetic and prepared outside, or copied/prepared inside, timed sections.
#include "engine/parallel_speculative.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){try{if(argc!=2)throw std::invalid_argument("usage: model_parallel_verifier_bench MODEL.gguf");LlamaModel model(argv[1],64,512ull<<20);model.set_threads(2);ThreadPool pool(2);constexpr int rounds=7;
 for(std::size_t k:{4u,8u})for(int reject=0;reject<2;++reject){const auto vocab=model.vocab_size();if(vocab<4)throw std::runtime_error("vocab too small");std::vector<int32_t> draft(k,1);std::vector<double> u(k,0);if(reject)u[0]=std::nextafter(1.,0.);std::vector<std::vector<double>> q(k,std::vector<double>(vocab,0));for(auto&row:q)row[1]=1;std::vector<PreparedProposal> ready;for(const auto&row:q)ready.emplace_back(row);
  std::vector<double> elapsed[3];std::uint64_t checksum[3]={};std::size_t accepted[3]={};std::vector<float> expected;int expected_token=-1;std::size_t expected_accepted=0;
  for(int r=0;r<rounds+1;++r)for(int j=0;j<3;++j){int mode=(r+j)%3;model.reset();auto prefix=model.prefill({1,2,3});auto start=Clock::now();SampledVerification result;
   if(mode==0)result=verify_sampled_draft_batched(model,draft,prefix,q,u,.42);
   else if(mode==1)result=verify_sampled_draft_parallel(model,draft,prefix,ready,u,.42,pool);
   else {std::vector<PreparedProposal> fresh;for(const auto&row:q)fresh.emplace_back(row);result=verify_sampled_draft_parallel(model,draft,prefix,fresh,u,.42,pool);}
   auto end=Clock::now();if(expected.empty()){expected=result.next_logits;expected_token=result.next_token;expected_accepted=result.accepted;}else if(result.next_logits!=expected || result.next_token!=expected_token || result.accepted!=expected_accepted)throw std::runtime_error("verifier output mismatch");
   if(r){elapsed[mode].push_back(std::chrono::duration<double,std::milli>(end-start).count());checksum[mode]+=result.next_token+1;accepted[mode]+=result.accepted;}
  }
  auto med=[](std::vector<double> a){std::sort(a.begin(),a.end());return a[a.size()/2];};std::cout<<"vocab="<<vocab<<" K="<<k<<" case="<<(reject?"reject_first":"all_accept")<<" serial_ms="<<med(elapsed[0])<<" parallel_cached_ms="<<med(elapsed[1])<<" parallel_prepare_ms="<<med(elapsed[2])<<" accepted="<<expected_accepted<<" checksums="<<checksum[0]<<','<<checksum[1]<<','<<checksum[2]<<" serial_samples=";for(auto x:elapsed[0])std::cout<<x<<',';std::cout<<" cached_samples=";for(auto x:elapsed[1])std::cout<<x<<',';std::cout<<" prepare_samples=";for(auto x:elapsed[2])std::cout<<x<<',';std::cout<<'\n';
 }
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

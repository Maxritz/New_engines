// Synthetic-proposal token generation through a real LlamaModel instance.
// Proposal is derived from target logits; this is NOT a real draft-model test.
#include "engine/llama_model.h"
#include "engine/sampling_primitives.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
int main(int argc,char**argv){try{if(argc!=2)throw std::invalid_argument("usage: model_sampling_primitives_bench MODEL.gguf");
 LlamaModel model(argv[1],64,512ull<<20);model.set_threads(2);if(model.vocab_size()<4)throw std::runtime_error("vocabulary too small");constexpr int ticks=16,rounds=7;std::vector<double> elapsed[2],decision[2];std::size_t accepted[2]={},tokens[2]={};std::uint64_t checksums[2]={};
 for(int r=0;r<rounds+1;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;model.reset();auto logits=model.prefill({1,2,3});std::mt19937_64 rng(5578+r);std::uniform_real_distribution<double> uniform(0,1);double decision_ms=0;auto start=Clock::now();
  for(int t=0;t<ticks;++t){const auto n=logits.size();auto maximum=*std::max_element(logits.begin(),logits.end());std::vector<double> q(n);double sum=0;for(std::size_t i=0;i<n;++i){q[i]=std::exp(double(logits[i])-maximum);sum+=q[i];}auto min=std::min_element(logits.begin(),logits.end())-logits.begin();for(auto&v:q)v=0.5*v/sum;q[min]+=0.5;
   double qsum=0;for(double v:q)qsum+=v;double draw=uniform(rng)*qsum,cumulative=0;std::int32_t proposed=-1,last=-1;for(std::size_t i=0;i<n;++i)if(q[i]>0){last=std::int32_t(i);cumulative+=q[i];if(draw<cumulative){proposed=last;break;}}if(proposed<0)proposed=last;if(proposed<0)throw std::runtime_error("empty proposal");
   double accept_u=uniform(rng),replace_u=uniform(rng);auto a=Clock::now();SpeculativeDecision result;
   if(mode){PreparedProposal prepared(std::move(q));result=gumbel_logits_decision(logits,prepared,proposed,accept_u,0x92fa,std::uint64_t(r*ticks+t));}
   else result=speculative_sample_logits_decision(logits,q,proposed,accept_u,replace_u);
   auto b=Clock::now();decision_ms+=ms(a,b);logits=model.decode(result.token);if(r){accepted[mode]+=result.accepted;++tokens[mode];checksums[mode]+=result.token+1;}
  }
  if(r){elapsed[mode].push_back(ms(start,Clock::now()));decision[mode].push_back(decision_ms);}
 }
 auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];};for(int mode=0;mode<2;++mode){std::cout<<"model="<<argv[1]<<" mode="<<(mode?"gumbel":"inverse")<<" vocab="<<model.vocab_size()<<" ticks="<<ticks<<" threads=2 rounds="<<rounds<<" median_total_ms="<<median(elapsed[mode])<<" median_decision_ms="<<median(decision[mode])<<" accepted="<<accepted[mode]<<" tokens="<<tokens[mode]<<" checksum="<<checksums[mode]<<" total_samples=";for(auto x:elapsed[mode])std::cout<<x<<',';std::cout<<" decision_samples=";for(auto x:decision[mode])std::cout<<x<<',';std::cout<<'\n';}
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

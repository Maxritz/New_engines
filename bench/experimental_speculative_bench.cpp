// Full decision benchmark (validation, target normalization and residual), not
// a precomputed-normalizer kernel microbenchmark or model-generation timing.
#include "engine/experimental_speculative.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
int main(){std::mt19937 rng(414);std::normal_distribution<float> normal(0,4);constexpr int rounds=9,repeats=12;
 for(std::size_t n:{32000u,151936u}){std::vector<float> logits(n);for(auto&v:logits)v=normal(rng);auto max=*std::max_element(logits.begin(),logits.end());std::vector<double> p(n),q(n);double sum=0;for(std::size_t i=0;i<n;++i){p[i]=std::exp(double(logits[i])-max);sum+=p[i];}for(auto&v:p)v/=sum;
  for(int reject=0;reject<3;++reject){q=p;const auto token=std::int32_t((reject==2?std::min_element(p.begin(),p.end()):std::max_element(p.begin(),p.end()))-p.begin());if(reject==1){for(auto&v:q)v*=0.5;q[token]+=0.5;}else if(reject==2){for(auto&v:q)v=0.999*v+0.001/n;}
   double au=reject?std::nextafter(1.,0.):0.5;std::vector<double> times[2];std::uint64_t checks[2]={};int differs=0,approx=0;
   for(int r=0;r<rounds+1;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto start=Clock::now();for(int k=0;k<repeats;++k){double u=(k+0.5)/repeats;SpeculativeDecision result;
      if(mode){auto x=experimental_speculative_logits_decision(logits,q,token,au,u);result=x.decision;approx+=x.approximate_residual;}
      else result=speculative_sample_logits_decision(logits,q,token,au,u);checks[mode]+=std::uint64_t(result.token+1)+result.accepted;
    }auto ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count()/repeats;if(r)times[mode].push_back(ms);}
   for(int k=0;k<100;++k){double u=(k+0.5)/100;auto a=speculative_sample_logits_decision(logits,q,token,au,u);auto b=experimental_speculative_logits_decision(logits,q,token,au,u);differs+=a.accepted!=b.decision.accepted||a.token!=b.decision.token;}
   auto med=[](std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];};std::cout<<"vocab="<<n<<" mode="<<(reject==0?"accept":reject==1?"reject":"near_target_reject")<<" baseline_ms="<<med(times[0])<<" experimental_ms="<<med(times[1])<<" grid_mismatches="<<differs<<" approximate_calls="<<approx<<" checksums="<<checks[0]<<','<<checks[1]<<" baseline_samples=";for(auto x:times[0])std::cout<<x<<',';std::cout<<" experiment_samples=";for(auto x:times[1])std::cout<<x<<',';std::cout<<'\n';
  }
 }
}

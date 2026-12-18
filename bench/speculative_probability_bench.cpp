// Probability-only experiment: excludes model forward, drafting and KV work.
#include "engine/speculative.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(){using namespace engine::cpu;constexpr std::size_t n=151936;constexpr int repeats=20,rounds=7;std::vector<float> z(n);std::vector<double> p(n),q(n);
 for(std::size_t i=0;i<n;++i)z[i]=float(int((i*71)%101)-50)/10;float m=*std::max_element(z.begin(),z.end());double sum=0;for(std::size_t i=0;i<n;++i){p[i]=std::exp(double(z[i])-m);sum+=p[i];}for(auto&x:p)x/=sum;
 for(int reject=0;reject<2;++reject){q=p;std::int32_t token=std::max_element(p.begin(),p.end())-p.begin();double u=0.5;
  if(reject){for(auto&v:q)v*=0.5;q[token]+=0.5;u=0.999;}
  std::vector<double> times[2];std::uint64_t checks[2]={};
  for(int r=0;r<rounds+1;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto start=Clock::now();for(int t=0;t<repeats;++t){SpeculativeDecision x;
   if(mode==0){std::vector<double> ref(n);float max=*std::max_element(z.begin(),z.end());double s=0;for(std::size_t i=0;i<n;++i){ref[i]=std::exp(double(z[i])-max);s+=ref[i];}for(auto& v:ref)v/=s;x=speculative_sample_decision(ref,q,token,u,0.42);}
   else x=speculative_sample_logits_decision(z,q,token,u,0.42);checks[mode]+=std::uint64_t(x.token+1)+x.accepted;}
   double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();if(r)times[mode].push_back(ms/repeats);
  }
  auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];};std::cout<<"vocab="<<n<<" forced="<<(reject?"reject":"accept")<<" baseline_ms="<<median(times[0])<<" candidate_ms="<<median(times[1])<<" checksum_match="<<(checks[0]==checks[1])<<" baseline_samples=";for(auto x:times[0])std::cout<<x<<',';std::cout<<" candidate_samples=";for(auto x:times[1])std::cout<<x<<',';std::cout<<'\n';if(checks[0]!=checks[1])return 1;
 }
}

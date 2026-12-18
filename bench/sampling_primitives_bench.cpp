// Synthetic full-vocabulary benchmark. No model forward, drafting or KV work.
#include "engine/sampling_primitives.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
int main(){std::mt19937 rng(318);std::normal_distribution<float> normal(0,4);constexpr int rounds=7,repeats=5;
 for(std::size_t n:{32000u,151936u}){std::vector<float> z(n);for(auto&v:z)v=normal(rng);float mx=*std::max_element(z.begin(),z.end());std::vector<double> p(n),q(n);double sum=0;for(std::size_t i=0;i<n;++i){p[i]=std::exp(double(z[i])-mx);sum+=p[i];}for(auto&v:p)v/=sum;
  std::vector<double> soft[3];volatile double sink=0;
  for(int r=0;r<rounds+1;++r)for(int j=0;j<3;++j){int mode=(r+j)%3;auto a=Clock::now();for(int k=0;k<repeats;++k){if(mode){auto s=mode==1?online_softmax(z):online_softmax_avx2(z);sink+=s.sum;}else{float m=-INFINITY;for(float x:z){if(!std::isfinite(x))return 1;m=std::max(m,x);}double d=0;for(float x:z)d+=std::exp(double(x)-m);sink+=d;}}auto t=std::chrono::duration<double,std::milli>(Clock::now()-a).count()/repeats;if(r)soft[mode].push_back(t);}
  auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];};
  std::cout<<"vocab="<<n<<" softmax_scalar_two_pass_ms="<<median(soft[0])<<" softmax_chunked_ms="<<median(soft[1])<<" softmax_avx2_ms="<<median(soft[2])<<" sink="<<sink<<'\n';
  for(int rejection=0;rejection<2;++rejection){q=p;auto token=std::int32_t(std::max_element(p.begin(),p.end())-p.begin());if(rejection){for(auto&v:q)v*=0.5;q[token]+=0.5;}PreparedProposal prepared(q);const double au=rejection?std::nextafter(1.,0.):0.5;std::vector<double> t[3];std::uint64_t checksum[3]={};
   for(int r=0;r<rounds+1;++r)for(int j=0;j<3;++j){int mode=(r+j)%3;auto a=Clock::now();for(int k=0;k<repeats;++k){SpeculativeDecision x;
    if(mode==0)x=speculative_sample_logits_decision(z,q,token,au,(k+0.5)/repeats);
    else if(mode==1)x=gumbel_logits_decision(z,prepared,token,au,991,std::uint64_t(r*repeats+k));
    else x=gumbel_logits_decision(z,PreparedProposal(q),token,au,991,std::uint64_t(r*repeats+k));checksum[mode]+=x.token+1+x.accepted;}
    auto ms=std::chrono::duration<double,std::milli>(Clock::now()-a).count()/repeats;if(r)t[mode].push_back(ms);
   }
   std::cout<<"vocab="<<n<<" case="<<(rejection?"forced_rejection":"accept")<<" baseline_inverse_ms="<<median(t[0])<<" gumbel_cached_ms="<<median(t[1])<<" gumbel_prepare_included_ms="<<median(t[2])<<" baseline_samples=";for(auto x:t[0])std::cout<<x<<',';std::cout<<" cached_samples=";for(auto x:t[1])std::cout<<x<<',';std::cout<<" prepare_samples=";for(auto x:t[2])std::cout<<x<<',';std::cout<<" checksums="<<checksum[0]<<','<<checksum[1]<<','<<checksum[2]<<'\n';
  }
 }
}

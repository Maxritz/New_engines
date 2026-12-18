// Acceptance verification only: all causal target logits and draft probability
// snapshots are prepared beforehand. No model, draft, KV or setup timing.
#include "engine/parallel_speculative.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
static int bonus(const float* z,std::size_t n,double u){auto max=finite_max_logits(z,n);std::vector<double> p(n);double sum=0;for(std::size_t i=0;i<n;++i){p[i]=std::exp(double(z[i])-max);sum+=p[i];}for(auto&v:p)v/=sum;int last=-1;double c=0;for(std::size_t i=0;i<n;++i)if(p[i]>0){last=i;c+=p[i];if(u<c)return last;}return last;}
static ParallelSampledDecision serial(const std::vector<float>& prefix,const std::vector<float>& all,const std::vector<int32_t>& draft,const std::vector<PreparedProposal>& q,const std::vector<double>& u,double f){
 const auto n=prefix.size();for(std::size_t i=0;i<draft.size();++i){const auto* row=i?all.data()+(i-1)*n:prefix.data();float mx=finite_max_logits(row,n);double sum=0;for(std::size_t j=0;j<n;++j)sum+=std::exp(double(row[j])-mx);auto proposed=std::exp(double(row[draft[i]])-mx);
  if(!(u[i]*(q[i].weights()[draft[i]]/q[i].total())*sum<proposed)){std::vector<float> copy(row,row+n);auto result=speculative_sample_logits_decision(copy,q[i].weights(),draft[i],u[i],f);if(result.accepted)throw std::runtime_error("invalid rejection");return {i,result.token};}}
 const auto* last=draft.empty()?prefix.data():all.data()+(draft.size()-1)*n;return {draft.size(),bonus(last,n,f)};
}
int main(){try{std::mt19937 rng(202);std::normal_distribution<float> normal(0,4);ThreadPool pool(2);constexpr int rounds=7,repeats=4;
 for(std::size_t n:{32000u,151936u})for(std::size_t k:{4u,8u}){std::vector<float> prefix(n),all(k*n);for(auto&x:prefix)x=normal(rng);for(auto&x:all)x=normal(rng);std::vector<PreparedProposal> q;std::vector<int32_t>d(k,0);for(std::size_t i=0;i<k;++i){std::vector<double> p(n,0);p[0]=1;q.emplace_back(std::move(p));}
  for(int mode=0;mode<3;++mode){std::vector<double> u(k,0);if(mode==1)u[0]=std::nextafter(1.,0.);if(mode==2)u[k/2]=std::nextafter(1.,0.);double final=.43;auto a=serial(prefix,all,d,q,u,final),b=parallel_sampled_decisions(prefix,all,d,q,u,final,pool);if(a.accepted!=b.accepted||a.next_token!=b.next_token)throw std::runtime_error("reference mismatch");
   std::vector<double> timings[2];std::uint64_t sums[2]={};for(int r=0;r<rounds+1;++r)for(int j=0;j<2;++j){int p=(r+j)%2;auto start=Clock::now();for(int x=0;x<repeats;++x){auto value=p?parallel_sampled_decisions(prefix,all,d,q,u,final,pool):serial(prefix,all,d,q,u,final);sums[p]+=value.accepted+value.next_token+1;}auto elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count()/repeats;if(r)timings[p].push_back(elapsed);}
   auto med=[](std::vector<double> a){std::sort(a.begin(),a.end());return a[a.size()/2];};std::cout<<"vocab="<<n<<" K="<<k<<" case="<<(mode==0?"all_accept":mode==1?"reject_first":"reject_middle")<<" threads_parallel=2 serial_ms="<<med(timings[0])<<" parallel_ms="<<med(timings[1])<<" accepted="<<a.accepted<<" checksum_match="<<(sums[0]==sums[1])<<" serial_samples=";for(auto x:timings[0])std::cout<<x<<',';std::cout<<" parallel_samples=";for(auto x:timings[1])std::cout<<x<<',';std::cout<<'\n';if(sums[0]!=sums[1])return 1;
  }
 }
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

#include "engine/parallel_speculative.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
static void check(bool x){if(!x)throw std::runtime_error("parallel verifier mismatch");}
static int sample_target(const std::vector<float>& z,double u){auto max=*std::max_element(z.begin(),z.end());std::vector<double> p(z.size());double sum=0,c=0;int last=-1;for(std::size_t i=0;i<z.size();++i){p[i]=std::exp(double(z[i])-max);sum+=p[i];}for(auto&x:p)x/=sum;for(std::size_t i=0;i<p.size();++i)if(p[i]>0){last=i;c+=p[i];if(u<c)return last;}return last;}
int main(){try{ThreadPool one(1),two(2),four(4);std::mt19937_64 rng(183);std::uniform_real_distribution<double> u(0,1);int checks=0,rejections=0,bonuses=0;
 for(int trial=0;trial<800;++trial){const std::size_t n=3+(rng()%40),k=rng()%7;std::vector<float> prefix(n),all(k*n);for(auto&x:prefix)x=float(int(rng()%1200)-600)/100;for(auto&x:all)x=float(int(rng()%1200)-600)/100;
  std::vector<int32_t> draft(k);std::vector<PreparedProposal> q;std::vector<double> us(k);for(std::size_t i=0;i<k;++i){std::vector<double> row(n);double sum=0;for(auto&x:row){x=double(1+rng()%100);sum+=x;}for(auto&x:row)x/=sum;q.emplace_back(std::move(row));draft[i]=rng()%n;us[i]=trial%7==0?0:u(rng);}double final=u(rng);
  std::size_t expected=0;int32_t token=-1;for(;expected<k;++expected){std::vector<float> row=expected?std::vector<float>(all.begin()+(expected-1)*n,all.begin()+expected*n):prefix;auto x=speculative_sample_logits_decision(row,q[expected].weights(),draft[expected],us[expected],final);if(!x.accepted){token=x.token;break;}}
  if(expected==k){auto row=k?std::vector<float>(all.end()-n,all.end()):prefix;token=sample_target(row,final);++bonuses;}else ++rejections;
  for(auto* pool:{&one,&two,&four}){auto got=parallel_sampled_decisions(prefix,all,draft,q,us,final,*pool);check(got.accepted==expected && got.next_token==token);++checks;}
 }
 check(rejections>100 && bonuses>100);
 // First committed-token distribution using actual draws from q. Acceptance
 // uniforms and the final residual/bonus uniform come from separate draws.
 {const std::vector<float> z{float(std::log(.1)),float(std::log(.3)),float(std::log(.6))};std::vector<float> flat;for(int i=0;i<3;++i)flat.insert(flat.end(),z.begin(),z.end());std::vector<PreparedProposal> q;for(int i=0;i<3;++i)q.emplace_back(std::vector<double>{.6,.3,.1});int hist[3]={},rejected=0;constexpr int draws=30000;
  for(int t=0;t<draws;++t){std::vector<int32_t> d(3);std::vector<double> us(3);for(int i=0;i<3;++i){double x=u(rng);d[i]=x<.6?0:x<.9?1:2;us[i]=u(rng);}auto result=parallel_sampled_decisions(z,flat,d,q,us,u(rng),two);int first=result.accepted?d[0]:result.next_token;++hist[first];rejected+=result.accepted==0;}
  check(rejected>5000 && std::abs(hist[0]/double(draws)-.1)<.012 && std::abs(hist[1]/double(draws)-.3)<.012 && std::abs(hist[2]/double(draws)-.6)<.012);
  std::cout<<"first_token_draws="<<draws<<" first_rejections="<<rejected<<" frequencies="<<hist[0]/double(draws)<<','<<hist[1]/double(draws)<<','<<hist[2]/double(draws)<<'\n';
 }
 // A later invalid acceptance row must propagate and leave the pool usable.
 {std::vector<float> prefix(16,0),flat(32,0);flat[0]=std::numeric_limits<float>::quiet_NaN();std::vector<PreparedProposal> q;q.emplace_back(std::vector<double>(16,1./16));q.emplace_back(std::vector<double>(16,1./16));bool bad=false;try{parallel_sampled_decisions(prefix,flat,{0,1},q,{0,0},0.5,two);}catch(const std::invalid_argument&){bad=true;}check(bad);flat[0]=0;auto result=parallel_sampled_decisions(prefix,flat,{0,1},q,{0,0},0.5,two);check(result.accepted==2);}
 // An invalid later row is irrelevant after a rejection, but must throw
 // if every preceding token is accepted. Verify all pool sizes and reuse.
 {std::vector<float> prefix{-10.f,0.f},flat{std::numeric_limits<float>::quiet_NaN(),0.f,0.f,0.f};
  std::vector<PreparedProposal> q;q.emplace_back(std::vector<double>{.9,.1});q.emplace_back(std::vector<double>{.9,.1});
  for(auto* pool:{&one,&two,&four}) {
   auto serial=speculative_sample_logits_decision(prefix,q[0].weights(),0,.5,.5);
   check(!serial.accepted);auto result=parallel_sampled_decisions(prefix,flat,{0,0},q,{.5,0.},.5,*pool);
   check(result.accepted==0 && result.next_token==serial.token);
   bool rejected=false;try{parallel_sampled_decisions(prefix,flat,{0,0},q,{0.,0.},.5,*pool);}catch(const std::invalid_argument&){rejected=true;}check(rejected);
   flat[0]=0;result=parallel_sampled_decisions(prefix,flat,{0,0},q,{0.,0.},.5,*pool);check(result.accepted==2);flat[0]=std::numeric_limits<float>::quiet_NaN();
  }
 }
 // Cover every first-rejection position and multiple invalid suffix rows.
 // The terminal bonus row is still required when all draft tokens accept.
 {constexpr std::size_t k=4;std::vector<float> prefix{-10.f,0.f};
  std::vector<PreparedProposal> q;for(std::size_t i=0;i<k;++i)q.emplace_back(std::vector<double>{.9,.1});
  const std::vector<std::int32_t> draft(k,0);
  for(auto* pool:{&one,&two,&four})for(std::size_t reject=0;reject<k;++reject){
   std::vector<float> flat(k*2);for(std::size_t i=0;i<k;++i){flat[2*i]=-10.f;flat[2*i+1]=0.f;}
   for(std::size_t i=reject+1;i<k;++i)flat[(i-1)*2]=i%2?std::numeric_limits<float>::infinity():std::numeric_limits<float>::quiet_NaN();
   std::vector<double> uniforms(k,0.);uniforms[reject]=.5;
   const auto result=parallel_sampled_decisions(prefix,flat,draft,q,uniforms,.5,*pool);
   const auto want=speculative_sample_logits_decision(prefix,q[reject].weights(),0,.5,.5);
   check(!want.accepted && result.accepted==reject && result.next_token==want.token);
   if(reject+1<k){uniforms[reject]=0.;bool invalid=false;
    try{parallel_sampled_decisions(prefix,flat,draft,q,uniforms,.5,*pool);}catch(const std::invalid_argument&){invalid=true;}check(invalid);}
  }
  std::vector<float> flat(k*2);flat.back()=std::numeric_limits<float>::quiet_NaN();bool invalid=false;
  try{parallel_sampled_decisions(prefix,flat,draft,q,std::vector<double>(k,0.),.5,two);}catch(const std::invalid_argument&){invalid=true;}check(invalid);
 }
 // Repeated cross-partition races: a later rejected row must never hide an
 // earlier invalid row, and a later invalid row must not hide a rejection.
 {constexpr std::size_t n=256,k=9;std::vector<float> prefix(n,0.f),flat(k*n,0.f);
  std::vector<PreparedProposal> q;for(std::size_t i=0;i<k;++i)q.emplace_back(std::vector<double>(n,1./n));
  const std::vector<std::int32_t> draft(k,0);
  for(auto* pool:{&one,&two,&four})for(std::size_t trial=0;trial<300;++trial){
   std::fill(flat.begin(),flat.end(),0.f);std::vector<double> uniforms(k,0.);
   const std::size_t early=1+trial%(k-2),late=early+1+trial%(k-early-1);
   flat[(early-1)*n]=std::numeric_limits<float>::quiet_NaN();
   flat[(late-1)*n]=-20.f;uniforms[late]=.5;
   bool invalid=false;try{parallel_sampled_decisions(prefix,flat,draft,q,uniforms,.5,*pool);}catch(const std::invalid_argument&){invalid=true;}check(invalid);
   flat[(early-1)*n]=-20.f;uniforms[early]=.5;flat[(late-1)*n]=std::numeric_limits<float>::infinity();
   auto got=parallel_sampled_decisions(prefix,flat,draft,q,uniforms,.5,*pool);
   check(got.accepted==early && got.next_token!=0);
  }
 }
 bool bad=false;try{parallel_sampled_decisions({0},{},{},{},{},1.,two);}catch(const std::invalid_argument&){bad=true;}check(bad);
 std::cout<<"serial_reference_comparisons="<<checks<<" rejections="<<rejections<<" bonuses="<<bonuses<<" pool_error_reuse=PASS\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

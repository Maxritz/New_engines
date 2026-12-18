#include "engine/sampling_primitives.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
static void check(bool value){if(!value)throw std::runtime_error("sampling primitive test failed");}
int main(){try{
 check((philox4x32_10({0,0,0,0},{0,0})==std::array<std::uint32_t,4>{0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8}));
 for(std::uint64_t i=0;i<100000;++i){auto u=philox_uniform_open(0xfeed,i,i*37);check(u>0 && u<1 && u==philox_uniform_open(0xfeed,i,i*37));}
 check(philox_uniform_open(~0ull,~0ull,~0ull)>0 && philox_uniform_open(~0ull,~0ull,~0ull)<1);
 std::mt19937_64 rng(897);
 for(std::size_t n:{1u,7u,8u,31u,32u,33u,65u,257u}){std::vector<float> values(n);for(float&v:values)v=float(int(rng()%20000)-10000)/17;check(finite_max_logits(values.data(),n)==*std::max_element(values.begin(),values.end()));
  for(float x:{std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()})for(std::size_t index:{std::size_t(0),n-1}){auto old=values[index];values[index]=x;bool failed=false;try{finite_max_logits(values.data(),n);}catch(const std::invalid_argument&){failed=true;}check(failed);values[index]=old;}}
 bool invalid_max=false;try{finite_max_logits(nullptr,0);}catch(const std::invalid_argument&){invalid_max=true;}check(invalid_max);
 std::vector<float> logits(10003);for(auto& x:logits)x=float(int(rng()%4000)-2000)/10;
 auto max=*std::max_element(logits.begin(),logits.end());double ref=0;for(float x:logits)ref+=std::exp(double(x)-max);
 for(auto chunk:{1u,7u,64u,4096u,20000u}){auto a=online_softmax(logits,chunk);auto av=online_softmax_avx2(logits,chunk);check(a.count==logits.size() && a.maximum==max && std::abs(a.sum-ref)<1e-10*ref && av.count==a.count && av.maximum==a.maximum && av.sum==a.sum);
  auto left=softmax_chunk(logits.data(),123),right=softmax_chunk(logits.data()+123,logits.size()-123);auto merged=merge_softmax(left,right);check(std::abs(merged.sum-ref)<1e-10*ref);}
 bool bad=false;try{online_softmax({},10);}catch(const std::invalid_argument&){bad=true;}check(bad);
 bad=false;try{softmax_chunk(nullptr,1);}catch(const std::invalid_argument&){bad=true;}check(bad);
 bad=false;try{online_softmax({0,std::numeric_limits<float>::infinity()});}catch(const std::invalid_argument&){bad=true;}check(bad);
 bad=false;try{online_softmax_avx2({0,0,0,0,0,0,0,std::numeric_limits<float>::quiet_NaN()});}catch(const std::invalid_argument&){bad=true;}check(bad);
 PreparedProposal prop({0.7,0.1,0.2});std::vector<double> p{0.1,0.3,0.6};int hist[3]={};
 for(std::uint64_t i=0;i<100000;++i)++hist[residual_gumbel(p,prop,777,i)];
 check(hist[0]==0 && std::abs(double(hist[1])/100000-1.0/3)<0.008 && std::abs(double(hist[2])/100000-2.0/3)<0.008);
 bad=false;try{residual_gumbel(p,PreparedProposal(p),0,0);}catch(const std::runtime_error&){bad=true;}check(bad);
 bad=false;try{PreparedProposal broken({0.3,0.5});}catch(const std::invalid_argument&){bad=true;}check(bad);
 check(residual_gumbel(p,prop,777,123)==residual_gumbel(p,prop,777,123));
 // Full rejection-sampling integration: draft and acceptance random streams
 // are independent from the per-vocabulary Philox stream.
 const std::vector<float> target{float(std::log(0.1)),float(std::log(0.3)),float(std::log(0.6))};
 const std::vector<double> q{0.6,0.3,0.1};PreparedProposal proposal(q);std::uniform_real_distribution<double> u(0,1);int output[3]={},accepted=0;
 for(std::uint64_t i=0;i<120000;++i){double v=u(rng);int token=v<q[0]?0:v<q[0]+q[1]?1:2;auto result=gumbel_logits_decision(target,proposal,token,u(rng),0x84af2,i,2);++output[result.token];accepted+=result.accepted;}
 check(std::abs(output[0]/120000.-0.1)<0.006 && std::abs(output[1]/120000.-0.3)<0.006 && std::abs(output[2]/120000.-0.6)<0.006 && accepted>0 && accepted<120000);
 // Acceptance path versus current implementation, excluding boundary ties.
 int decisions=0;for(int i=0;i<10000;++i){std::vector<float> z(8);std::vector<double> qv(8);double sum=0;for(int j=0;j<8;++j){z[j]=float(int(rng()%1600)-800)/100;qv[j]=double(1+rng()%100);sum+=qv[j];}for(auto&v:qv)v/=sum;auto token=std::int32_t(rng()%8);double au=u(rng);auto expected=speculative_sample_logits_decision(z,qv,token,au,0.5);auto got=gumbel_logits_decision(z,PreparedProposal(qv),token,au,17,i,3);check(expected.accepted==got.accepted);++decisions;}
 std::cout<<"philox_known_vector=PASS softmax_chunks=PASS residual_frequency="<<hist[1]/100000.<<','<<hist[2]/100000.<<" target_frequency="<<output[0]/120000.<<','<<output[1]/120000.<<','<<output[2]/120000.<<" acceptance_comparisons="<<decisions<<" zero_residual=PASS\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

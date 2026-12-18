// Real-model scheduler/cache integration. Identical draft and target ensure
// acceptance; this is NOT evidence of a speedup or a distinct drafter's quality.
#include "engine/speculative.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace engine::cpu;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::invalid_argument("usage: speculative_stream_real MODEL.gguf");
 LlamaModel target(argv[1],32,512ull<<20), draft(argv[1],32,512ull<<20);
 target.set_threads(2);draft.set_threads(2);
 for(int i=0;i<2;++i){target.create_sequence(i);draft.create_sequence(i);}
 auto a=target.decode_sequences({{0,23},{1,71}}),b=draft.decode_sequences({{0,23},{1,71}});
 std::vector<SpeculativeStream> streams={{0,a[0],b[0]},{1,a[1],b[1]}};std::mt19937_64 rng(91273);
 auto result=speculative_stream_step(target,draft,streams,2,{},rng);
 for(int i=0;i<2;++i)if(result[i].accepted!=2||result[i].tokens.size()!=3||target.sequence_position(i)!=4||draft.sequence_position(i)!=4)throw std::runtime_error("scheduler outcome");
 // Replay the committed tokens through separate sequence IDs in the target.
 for(int i=0;i<2;++i)target.create_sequence(i+2);
 auto replay=target.decode_sequences({{2,23},{3,71}});
 for(int j=0;j<3;++j)replay=target.decode_sequences({{2,result[0].tokens[j]},{3,result[1].tokens[j]}});
 double maxlog=0,maxkv=0;std::size_t logcount=0,kvcount=0;
 for(int i=0;i<2;++i){for(std::size_t j=0;j<replay[i].size();++j){double d=std::abs(double(replay[i][j])-streams[i].target_logits[j]);if(!std::isfinite(d)||d>1e-5)throw std::runtime_error("logit replay mismatch");maxlog=std::max(maxlog,d);++logcount;}
  for(std::size_t layer=0;layer<28;++layer){std::vector<float> k,v,rk,rv,dk,dv;target.copy_sequence_kv(i,layer,k,v);target.copy_sequence_kv(i+2,layer,rk,rv);draft.copy_sequence_kv(i,layer,dk,dv);if(k.size()!=rk.size()||v.size()!=rv.size()||k.size()!=dk.size()||v.size()!=dv.size())throw std::runtime_error("KV shape");for(std::size_t j=0;j<k.size();++j){double e=std::max({std::abs(double(k[j])-rk[j]),std::abs(double(v[j])-rv[j]),std::abs(double(k[j])-dk[j]),std::abs(double(v[j])-dv[j])});if(!std::isfinite(e)||e>1e-5)throw std::runtime_error("KV replay mismatch");maxkv=std::max(maxkv,e);kvcount+=2;}}
 }
 // Group an actual target distribution by token-ID mod 3, construct a
 // different normalized draft distribution, and test rejection sampling over
 // 250k draws. This is a grouped decision test, not a real drafter benchmark.
 const auto maximum=*std::max_element(a[0].begin(),a[0].end());std::vector<double> p(3,0),q(3);double sum=0;
 for(std::size_t i=0;i<a[0].size();++i){double x=std::exp(double(a[0][i])-maximum);p[i%3]+=x;sum+=x;}
 for(auto& x:p)x/=sum;
 q[0]=p[0]*3;q[1]=p[1];q[2]=p[2]*0.3;sum=q[0]+q[1]+q[2];for(auto& x:q)x/=sum;
 std::mt19937_64 generator(1791);std::uniform_real_distribution<double> u(0,1);int hist[3]={},rejects=0;constexpr int count=250000;
 for(int i=0;i<count;++i){double v=u(generator);int token=v<q[0]?0:v<q[0]+q[1]?1:2;auto r=speculative_sample_decision(p,q,token,u(generator),u(generator));++hist[r.token];rejects+=!r.accepted;}
 if(rejects<1000)throw std::runtime_error("insufficient rejection coverage");
 for(int i=0;i<3;++i)if(std::abs(double(hist[i])/count-p[i])>0.006)throw std::runtime_error("distribution mismatch");
 std::cout<<"streams=2 draft_depth=2 identical_models=1 logits="<<logcount<<" max_logit_abs="<<maxlog<<" kv_values="<<kvcount<<" max_kv_abs="<<maxkv<<" grouped_draws="<<count<<" rejected="<<rejects<<" target="<<p[0]<<','<<p[1]<<','<<p[2]<<" observed="<<double(hist[0])/count<<','<<double(hist[1])/count<<','<<double(hist[2])/count<<" PASS\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

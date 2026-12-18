// Distinct real quantizations of one model, same token semantics. Not a GPU or
// throughput benchmark. Stop after first token to sample a known distribution.
#include "engine/speculative.h"
#include "engine/gguf.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
static std::vector<double> prob(const std::vector<float>& z){auto max=*std::max_element(z.begin(),z.end());std::vector<double> p(z.size());double s=0;for(std::size_t i=0;i<z.size();++i){p[i]=std::exp(double(z[i])-max);s+=p[i];}for(auto& x:p)x/=s;return p;}
int main(int argc,char**argv){try{
 if(argc!=4)throw std::invalid_argument("usage: speculative_distinct_real TARGET.gguf DRAFT.gguf TRIALS");int trials=std::stoi(argv[3]);if(trials<10||trials>10000)throw std::invalid_argument("trial count");
 auto tokens=[](const char* path){return engine::gguf::read_string_array(path,"tokenizer.ggml.tokens",1000000,256ull<<20);};
 if(tokens(argv[1])!=tokens(argv[2]) || engine::gguf::read_float_array(argv[1],"tokenizer.ggml.scores",1000000)!=engine::gguf::read_float_array(argv[2],"tokenizer.ggml.scores",1000000) || engine::gguf::read_int32_array(argv[1],"tokenizer.ggml.token_type",1000000)!=engine::gguf::read_int32_array(argv[2],"tokenizer.ggml.token_type",1000000))throw std::runtime_error("different vocabulary semantics");
 LlamaModel target(argv[1],16,512ull<<20),draft(argv[2],16,512ull<<20);target.set_threads(2);draft.set_threads(2);
 if(target.vocab_size()!=draft.vocab_size())throw std::runtime_error("vocab mismatch");for(int i=0;i<4;++i){target.create_sequence(i);draft.create_sequence(i);}
 std::vector<std::int32_t> stops(target.vocab_size());std::iota(stops.begin(),stops.end(),0);std::mt19937_64 rng(57031);int hist[4]={},rejected=0;double expected[4]={},qexpected[4]={},tv=0;std::size_t checked=0;double maxdiff=0;
 for(int trial=0;trial<trials;++trial){
  for(int i=0;i<4;++i){target.reset_sequence(i);draft.reset_sequence(i);}
  auto a=target.decode_sequences({{0,23},{1,23}}),b=draft.decode_sequences({{0,23},{1,23}});
  if(trial==0){auto p=prob(a[0]),q=prob(b[0]);for(std::size_t i=0;i<p.size();++i){expected[i%4]+=p[i];qexpected[i%4]+=q[i];tv+=std::abs(p[i]-q[i]);}tv*=0.5;if(tv<1e-8)throw std::runtime_error("models yielded indistinguishable distributions");}
  std::vector<SpeculativeStream> streams={{0,a[0],b[0]},{1,a[1],b[1]}};auto out=speculative_stream_step(target,draft,streams,1,stops,rng);
  for(int i=0;i<2;++i){if(out[i].tokens.size()!=1||!out[i].stopped)throw std::runtime_error("stop/length");++hist[out[i].tokens[0]%4];rejected+=out[i].accepted==0;}
  if(trial%20==0){target.decode_sequences({{2,23},{3,23}});draft.decode_sequences({{2,23},{3,23}});auto ar=target.decode_sequences({{2,out[0].tokens[0]},{3,out[1].tokens[0]}}),br=draft.decode_sequences({{2,out[0].tokens[0]},{3,out[1].tokens[0]}});
   for(int i=0;i<2;++i){for(std::size_t k=0;k<ar[i].size();++k){double e=std::max(std::abs(double(ar[i][k])-streams[i].target_logits[k]),std::abs(double(br[i][k])-streams[i].draft_logits[k]));if(!std::isfinite(e)||e>1e-5)throw std::runtime_error("replay logits mismatch");maxdiff=std::max(maxdiff,e);++checked;}
    for(int model=0;model<2;++model){auto& m=model?draft:target;std::vector<float> k,v,rk,rv;m.copy_sequence_kv(i,0,k,v);m.copy_sequence_kv(i+2,0,rk,rv);if(k!=rk||v!=rv)throw std::runtime_error("KV replay mismatch");}}
  }
 }
 // Independent multi-depth replay: exercise variable acceptance, bonus,
 // correction and stream continuation with both real model caches.
 int depth_accept=0,depth_reject=0,depth_bonus=0;
 for(int trial=0;trial<100;++trial){
  for(int i=0;i<4;++i){target.reset_sequence(i);draft.reset_sequence(i);}
  auto a=target.decode_sequences({{0,23},{1,71}}),b=draft.decode_sequences({{0,23},{1,71}});
  std::vector<SpeculativeStream> streams={{0,a[0],b[0]},{1,a[1],b[1]}};auto out=speculative_stream_step(target,draft,streams,3,{},rng);
  auto ar=target.decode_sequences({{2,23},{3,71}}),br=draft.decode_sequences({{2,23},{3,71}});
  for(int i=0;i<2;++i){depth_accept+=out[i].accepted;if(out[i].accepted==3)++depth_bonus;else ++depth_reject;
   for(auto token:out[i].tokens){ar[i]=target.decode_sequences({{std::uint64_t(i+2),token}})[0];br[i]=draft.decode_sequences({{std::uint64_t(i+2),token}})[0];}
   for(std::size_t k=0;k<ar[i].size();++k){auto e=std::max(std::abs(double(ar[i][k])-streams[i].target_logits[k]),std::abs(double(br[i][k])-streams[i].draft_logits[k]));if(!std::isfinite(e)||e>1e-5)throw std::runtime_error("multi-depth replay logits mismatch");}
   for(int model=0;model<2;++model){auto& m=model?draft:target;std::vector<float> k,v,rk,rv;m.copy_sequence_kv(i,0,k,v);m.copy_sequence_kv(i+2,0,rk,rv);if(k!=rk||v!=rv)throw std::runtime_error("multi-depth KV replay mismatch");}
  }
 }
 if(!depth_reject||!depth_bonus)throw std::runtime_error("multi-depth branch coverage");
 std::cout<<"multi_depth=3 streams=200 accepted="<<depth_accept<<" corrections="<<depth_reject<<" bonuses="<<depth_bonus<<" replay=PASS\n";
 const double tolerance=6*std::sqrt(0.25/(2*trials))+0.002;
 if(std::abs(double(rejected)/(2*trials)-tv)>tolerance)throw std::runtime_error("rejection frequency mismatch");
 std::cout<<"trials="<<trials<<" draws="<<2*trials<<" rejections="<<rejected<<" target_draft_tv="<<tv<<" checked_logits="<<checked<<" replay_max_abs="<<maxdiff<<"\n";
 for(int k=0;k<4;++k){double obs=double(hist[k])/(2*trials);std::cout<<"bin="<<k<<" target="<<expected[k]<<" draft="<<qexpected[k]<<" observed="<<obs<<"\n";if(std::abs(obs-expected[k])>tolerance)throw std::runtime_error("sample frequency mismatch");}
 std::cout<<"PASS (same underlying model, different quantizations; no performance claim)\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

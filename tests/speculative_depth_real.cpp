// Real distinct quantizations: depth-batched sampling, replay and stops.
#include "engine/speculative.h"
#include "engine/gguf.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
int main(int argc,char**argv){try{
 if(argc!=3)throw std::invalid_argument("usage: speculative_depth_real TARGET DRAFT");
 auto tok=[](const char*p){return engine::gguf::read_string_array(p,"tokenizer.ggml.tokens",1000000,256ull<<20);};
 if(tok(argv[1])!=tok(argv[2]) || engine::gguf::read_float_array(argv[1],"tokenizer.ggml.scores",1000000)!=engine::gguf::read_float_array(argv[2],"tokenizer.ggml.scores",1000000) || engine::gguf::read_int32_array(argv[1],"tokenizer.ggml.token_type",1000000)!=engine::gguf::read_int32_array(argv[2],"tokenizer.ggml.token_type",1000000))throw std::runtime_error("incompatible tokenizer");
 LlamaModel a(argv[1],16,512ull<<20),b(argv[2],16,512ull<<20);a.set_threads(2);b.set_threads(2);a.create_sequence(0);b.create_sequence(0);std::mt19937_64 rng(192837);int rejections=0,bonuses=0,stopped=0;double maxerr=0;
 for(int trial=0;trial<100;++trial){a.reset();b.reset();a.reset_sequence(0);b.reset_sequence(0);auto p=a.prefill({23}),q=b.prefill({23});a.decode_sequences({{0,23}});b.decode_sequences({{0,23}});
  std::vector<std::int32_t> stops;if(trial%3==0){stops.resize(a.vocab_size());for(std::size_t i=0;i<stops.size();++i)stops[i]=i;}
  auto step=speculative_depth_step(a,b,p,q,3,stops,rng);if(step.stopped)++stopped;else if(step.accepted==3)++bonuses;else ++rejections;
  if(step.tokens.empty() || step.tokens.size()!=step.accepted+(step.stopped && step.tokens.size()==step.accepted?0:1) || a.position()!=1+step.tokens.size() || b.position()!=a.position())throw std::runtime_error("step length");
  std::vector<float> ar,br;for(auto t:step.tokens){ar=a.decode_sequences({{0,t}})[0];br=b.decode_sequences({{0,t}})[0];}
  for(std::size_t i=0;i<p.size();++i){auto e=std::max(std::abs(double(ar[i])-p[i]),std::abs(double(br[i])-q[i]));if(!std::isfinite(e)||e>0.0001)throw std::runtime_error("replay logits mismatch");maxerr=std::max(maxerr,e);}
  for(int i=0;i<2;++i){auto&m=i?b:a;std::vector<float> k,v,rk,rv;m.copy_kv_cache(0,k,v);m.copy_sequence_kv(0,0,rk,rv);if(k.size()!=rk.size()||v.size()!=rv.size())throw std::runtime_error("kv shape");for(std::size_t j=0;j<k.size();++j)if(std::abs(k[j]-rk[j])>0.0001 || std::abs(v[j]-rv[j])>0.0001)throw std::runtime_error("KV mismatch");}
 }
 if(!rejections||!bonuses||!stopped)throw std::runtime_error("missing branch coverage");
 // Distribution of a stopped first token under the real target logits.
 double expected[4]={},observed[4]={};a.reset();auto logits=a.prefill({23});auto maximum=*std::max_element(logits.begin(),logits.end());double sum=0;
 for(std::size_t i=0;i<logits.size();++i){double w=std::exp(double(logits[i])-maximum);expected[i%4]+=w;sum+=w;}for(double& x:expected)x/=sum;
 std::vector<std::int32_t> stops(a.vocab_size());for(std::size_t i=0;i<stops.size();++i)stops[i]=i;
 for(int trial=0;trial<1000;++trial){a.reset();b.reset();auto p=a.prefill({23}),q=b.prefill({23});auto step=speculative_depth_step(a,b,p,q,3,stops,rng);if(!step.stopped || step.tokens.size()!=1)throw std::runtime_error("first stop");++observed[step.tokens[0]%4];}
 for(int i=0;i<4;++i){observed[i]/=1000;if(std::abs(observed[i]-expected[i])>0.1)throw std::runtime_error("first-token histogram mismatch");}
 std::cout<<"draws=1000 target="<<expected[0]<<','<<expected[1]<<','<<expected[2]<<','<<expected[3]<<" observed="<<observed[0]<<','<<observed[1]<<','<<observed[2]<<','<<observed[3]<<"\n";
 // Failure must leave both caches, caller logits and generator unchanged.
 auto p=a.prefill({23}),q=b.prefill({23});auto oldp=p,oldq=q;auto oldrng=rng;auto pa=a.position(),pb=b.position();bool failed=false;try{speculative_depth_step(a,b,p,q,100,{},rng);}catch(const std::exception&){failed=true;}
 if(!failed||a.position()!=pa||b.position()!=pb||p!=oldp||q!=oldq||rng!=oldrng)throw std::runtime_error("transaction rollback");
 // Target prefill failure occurs *after* the draft has advanced.
 LlamaModel small(argv[1],2,512ull<<20),larger(argv[2],16,512ull<<20);auto sp=small.prefill({23}),sq=larger.prefill({23});auto savedp=sp,savedq=sq;auto savedrng=rng;failed=false;
 try{speculative_depth_step(small,larger,sp,sq,3,{},rng);}catch(const std::exception&){failed=true;}
 if(!failed || small.position()!=1 || larger.position()!=1 || sp!=savedp || sq!=savedq || rng!=savedrng)throw std::runtime_error("post-draft target failure rollback");
 std::cout<<"trials=100 corrections="<<rejections<<" bonuses="<<bonuses<<" stopped="<<stopped<<" max_replay_abs="<<maxerr<<" rollback=PASS\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

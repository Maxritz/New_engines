#include "engine/parallel_speculative.h"
#include "engine/gguf.h"
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
static std::size_t layers(const char* path){for(const auto& m:engine::gguf::inspect(path).metadata)if(m.key=="llama.block_count")return std::stoull(m.value);throw std::runtime_error("missing block count");}
int main(int argc,char**argv){try{
 if(argc!=3)throw std::invalid_argument("usage: parallel_depth_real TARGET DRAFT");
 auto toks=[](const char* p){return engine::gguf::read_string_array(p,"tokenizer.ggml.tokens",1000000,256ull<<20);};
 if(toks(argv[1])!=toks(argv[2]) || engine::gguf::read_float_array(argv[1],"tokenizer.ggml.scores",1000000)!=engine::gguf::read_float_array(argv[2],"tokenizer.ggml.scores",1000000) || engine::gguf::read_int32_array(argv[1],"tokenizer.ggml.token_type",1000000)!=engine::gguf::read_int32_array(argv[2],"tokenizer.ggml.token_type",1000000))throw std::runtime_error("tokenizer mismatch");
 LlamaModel a(argv[1],16,512ull<<20),b(argv[2],16,512ull<<20),c(argv[1],16,512ull<<20),d(argv[2],16,512ull<<20);a.set_threads(2);b.set_threads(2);c.set_threads(2);d.set_threads(2);ThreadPool pool(2);std::mt19937_64 r(909),s=r;int reject=0,bonus=0,stopped=0,avoided=0;auto observer=[](void* p,const char* name,std::size_t,const float*,std::size_t){if(std::string(name)=="result_output")++*static_cast<int*>(p);};const std::size_t nlayers[2]={layers(argv[1]),layers(argv[2])};
 for(int trial=0;trial<120;++trial){a.reset();b.reset();c.reset();d.reset();auto p=a.prefill({23}),q=b.prefill({23}),pp=c.prefill({23}),qq=d.prefill({23});std::vector<std::int32_t> stops;if(trial%3==0)for(std::size_t i=0;i<a.vocab_size();++i)stops.push_back(i);
  int serial_calls=0,parallel_calls=0;b.set_tensor_observer(observer,&serial_calls);d.set_tensor_observer(observer,&parallel_calls);
  const int depth=trial%5;auto x=speculative_depth_step(a,b,p,q,depth,stops,r);auto y=speculative_depth_step_parallel(c,d,pp,qq,depth,stops,s,pool);b.set_tensor_observer(nullptr);d.set_tensor_observer(nullptr);
  if(parallel_calls>serial_calls || serial_calls-parallel_calls>1)throw std::runtime_error("unexpected draft forward count");avoided+=serial_calls-parallel_calls;
  if(x.tokens!=y.tokens||x.accepted!=y.accepted||x.stopped!=y.stopped||p!=pp||q!=qq||r!=s||a.position()!=c.position()||b.position()!=d.position())throw std::runtime_error("step mismatch");
  if(x.stopped)++stopped;else if(x.accepted<std::size_t(depth))++reject;else ++bonus;
  for(int pair=0;pair<2;++pair){auto&one=pair?b:a;auto&two=pair?d:c;for(std::size_t i=0;i<nlayers[pair];++i){std::vector<float> k,v,kk,vv;one.copy_kv_cache(i,k,v);two.copy_kv_cache(i,kk,vv);if(k!=kk||v!=vv)throw std::runtime_error("KV mismatch");}}
 }
 if(!avoided)throw std::runtime_error("no avoided draft forwards tested");
 LlamaModel small(argv[1],2,512ull<<20),large(argv[2],16,512ull<<20);auto p=small.prefill({23}),q=large.prefill({23}),op=p,oq=q;auto saved=r;bool fail=false;try{speculative_depth_step_parallel(small,large,p,q,3,{},r,pool);}catch(const std::exception&){fail=true;}if(!fail||small.position()!=1||large.position()!=1||p!=op||q!=oq||r!=saved)throw std::runtime_error("rollback failure");
 std::cout<<"trials=120 rejections="<<reject<<" bonuses="<<bonus<<" stopped="<<stopped<<" draft_forwards_avoided="<<avoided<<" all_layer_kv_rng_logits=PASS post_draft_rollback=PASS\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

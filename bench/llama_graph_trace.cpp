// Diagnostic only: ggml scheduler callback forces graph splits and synchronization.
// Do not compare per-node timings directly to an uninstrumented graph.
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
using Clock=std::chrono::steady_clock;
struct Stat {std::size_t calls=0;double ms=0;};
struct Probe {bool enabled=false;Clock::time_point start;std::map<std::string,Stat> stats;};
static bool eval(ggml_tensor* t,bool ask,void* ptr){auto& p=*static_cast<Probe*>(ptr);if(ask){if(p.enabled){p.start=Clock::now();return true;}return false;}
 if(p.enabled){auto end=Clock::now();auto* w=t->src[0];std::string key=std::string(ggml_op_name(t->op))+" name="+t->name;
 if(w){key+=" src=";key+=w->name;key+=" type=";key+=ggml_type_name(w->type);key+=" shape="+std::to_string(w->ne[0])+"x"+std::to_string(w->ne[1]);}
 key+=" out="+std::to_string(t->ne[0])+"x"+std::to_string(t->ne[1]);auto& s=p.stats[key];s.calls++;s.ms+=std::chrono::duration<double,std::milli>(end-p.start).count();}
 return true;}
int main(int argc,char**argv){if(argc!=3 || (std::string(argv[2])!="--flash" && std::string(argv[2])!="--no-flash")){std::cerr<<"usage: llama_graph_trace MODEL --flash|--no-flash\n";return 2;}try{
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* model=llama_model_load_from_file(argv[1],mp);if(!model)throw std::runtime_error("model load");
 Probe probe;auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=2;cp.n_threads_batch=2;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=std::string(argv[2])=="--flash"?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;
 auto* plain=llama_init_from_model(model,cp);cp.cb_eval=eval;cp.cb_eval_user_data=&probe;auto* traced=llama_init_from_model(model,cp);if(!plain||!traced)throw std::runtime_error("context init");const auto* vocab=llama_model_get_vocab(model);const auto nv=llama_vocab_n_tokens(vocab);if(nv<4)throw std::runtime_error("vocab");
 std::vector<llama_token> prefix(32),tokens(16);for(int i=0;i<32;++i)prefix[i]=1+(i*97+17)%(nv-1);for(int i=0;i<16;++i)tokens[i]=1+(i*131+23)%(nv-1);
 auto run=[&](llama_context* ctx,bool use_probe,int r){llama_memory_clear(llama_get_memory(ctx),true);probe.enabled=use_probe;probe.stats.clear();auto a=Clock::now();if(llama_decode(ctx,llama_batch_get_one(prefix.data(),32)))throw std::runtime_error("prefill");auto b=Clock::now();auto pref=probe.stats;probe.stats.clear();auto decode_start=Clock::now();for(auto&tok:tokens)if(llama_decode(ctx,llama_batch_get_one(&tok,1)))throw std::runtime_error("decode");auto c=Clock::now();probe.enabled=false;auto dec=probe.stats;
 std::cout<<"timing traced="<<use_probe<<" run="<<r<<" prefill_ms="<<std::chrono::duration<double,std::milli>(b-a).count()<<" decode_ms="<<std::chrono::duration<double,std::milli>(c-decode_start).count()<<'\n';
 if(use_probe&&r){for(auto&phase:{std::pair<const char*,std::map<std::string,Stat>*>("prefill",&pref),{"decode",&dec}}){std::vector<std::pair<std::string,Stat>> sorted(phase.second->begin(),phase.second->end());std::sort(sorted.begin(),sorted.end(),[](const auto&x,const auto&y){return x.second.ms>y.second.ms;});for(auto&item:sorted)std::cout<<"graph phase="<<phase.first<<" run="<<r<<" calls="<<item.second.calls<<" ms="<<item.second.ms<<" "<<item.first<<'\n';}}
 };
 for(int r=0;r<=3;++r)for(int j=0;j<2;++j){bool t=(r+j)%2;run(t?traced:plain,t,r);}llama_free(traced);llama_free(plain);llama_model_free(model);llama_backend_free();
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

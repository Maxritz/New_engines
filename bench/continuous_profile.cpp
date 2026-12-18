// Compare outer-wall, API-wall and instrumented model/graph wall times.
// The optional ggml CPU counters are installed by tools/instrument_ggml_cpu.py.
// Trace scopes include scheduling/waits; they are NOT pure FLOP time.
#include "engine/llama_model.h"
#include "engine/trace.h"
#include "llama.h"
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
static const char* names[]={"embed","query","key","value","attention_kv","attn_out","gate","up","down","head","rope","moe_ffn","pack","qkv","scratch","norm","pool_wait_nested","moe_routing_nested","moe_expert_critical_nested","moe_expert_worker_sum_nested"};
int main(int argc,char**argv){try{
 if(argc<2 || argc>3)throw std::invalid_argument("usage: continuous_profile MODEL.gguf [REFERENCE.gguf]");
 using namespace engine::cpu;LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);for(int i=0;i<4;++i)m.create_sequence(i);
 llama_log_set([](ggml_log_level l,const char* s,void*){if(l>=GGML_LOG_LEVEL_ERROR)std::cerr<<s;},nullptr);llama_backend_init();
 auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* model=llama_model_load_from_file(argc==3?argv[2]:argv[1],mp);if(!model)throw std::runtime_error("reference load");
 auto cp=llama_context_default_params();cp.n_ctx=1024;cp.n_seq_max=4;cp.n_batch=4;cp.n_ubatch=4;cp.n_threads=2;cp.n_threads_batch=2;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;auto* ctx=llama_init_from_model(model,cp);if(!ctx || llama_n_ctx_seq(ctx)!=256)throw std::runtime_error("reference context");
 auto reset=reinterpret_cast<void(*)(bool)>(dlsym(RTLD_DEFAULT,"arena_ggml_profile_reset"));auto read=reinterpret_cast<std::uint64_t(*)()>(dlsym(RTLD_DEFAULT,"arena_ggml_profile_ns"));if(!reset||!read)throw std::runtime_error("missing instrumented ggml CPU library");
 double checksum=0;
 for(int r=0;r<7;++r)for(int order=0;order<2;++order){int mode=(r+order)%2;bool traced=r%2!=0;Trace trace;m.set_trace(traced?&trace:nullptr);reset(traced);
  if(mode==0)for(int i=0;i<4;++i)m.reset_sequence(i);else llama_memory_clear(llama_get_memory(ctx),true);
  double api=0;auto outer_start=Clock::now();
  for(int tick=0;tick<4;++tick){std::vector<SequenceToken> req;llama_token token[4];llama_pos pos[4];llama_seq_id seq[4],*ptr[4];int32_t ns[4];int8_t want[4];
   for(int i=0;i<4;++i){token[i]=1+(tick*131+i*71+17)%(m.vocab_size()-1);req.push_back({std::uint64_t(i),token[i]});pos[i]=tick;seq[i]=i;ptr[i]=&seq[i];ns[i]=1;want[i]=1;}
   auto b=Clock::now();if(mode==0){auto logits=m.decode_sequences(req);checksum+=logits.back()[0];}
   else {llama_batch batch{};batch.n_tokens=4;batch.token=token;batch.pos=pos;batch.n_seq_id=ns;batch.seq_id=ptr;batch.logits=want;if(llama_decode(ctx,batch))throw std::runtime_error("reference decode");for(int i=0;i<4;++i){auto* logits=llama_get_logits_ith(ctx,i);if(!logits)throw std::runtime_error("missing logits");checksum+=logits[0];}}
   api+=ms(b,Clock::now());
  }
  auto outer=ms(outer_start,Clock::now());if(r){std::cout<<"run="<<r<<" engine="<<(mode?"llama":"ours")<<" traced="<<traced<<" outer_ms="<<outer<<" api_ms="<<api;if(mode && traced)std::cout<<" graph_compute_ms="<<read()/1e6;if(!mode && traced){double sum=0;for(std::size_t i=0;i<trace.entries.size();++i){auto x=trace.entries[i].nanoseconds/1e6;std::cout<<' '<<names[i]<<"_ms="<<x;if(i<std::size_t(TraceOp::PoolWait))sum+=x;}std::cout<<" scopes_sum_ms="<<sum;}std::cout<<'\n';}
  reset(false);m.set_trace(nullptr);
 }
 std::cout<<"checksum="<<checksum<<"\n";llama_free(ctx);llama_model_free(model);llama_backend_free();
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

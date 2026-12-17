// For tools/instrument_llama_cpu.py's pinned disposable llama.cpp build only.
// No scheduler callback: instrumented thread zero measures each node through
// the EXISTING graph barrier. Intervals include wait, not CPU time; aggregation
// and clock calls perturb execution. Never use concurrently with other graphs.
#include "llama.h"
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) { try {
 if(argc!=3 || (std::string(argv[2])!="--flash" && std::string(argv[2])!="--no-flash")) throw std::runtime_error("usage: llama_cpu_node_profile MODEL --flash|--no-flash");
 llama_backend_init();auto* lib=dlopen("libggml-cpu.so",RTLD_NOW|RTLD_NOLOAD);if(!lib)throw std::runtime_error("CPU library not loaded");
 auto phase=reinterpret_cast<void(*)(int)>(dlsym(lib,"sherlock_phase"));auto dump=reinterpret_cast<void(*)()>(dlsym(lib,"sherlock_dump"));if(!phase||!dump)throw std::runtime_error("reference library lacks Sherlock instrumentation");
 auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* m=llama_model_load_from_file(argv[1],mp);if(!m)throw std::runtime_error("model");auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=2;cp.n_threads_batch=2;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=std::string(argv[2])=="--flash"?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;auto* ctx=llama_init_from_model(m,cp);if(!ctx)throw std::runtime_error("context");
 int nv=llama_vocab_n_tokens(llama_model_get_vocab(m));std::vector<llama_token> pre(32),dec(16);for(int i=0;i<32;i++)pre[i]=1+(i*97+17)%(nv-1);for(int i=0;i<16;i++)dec[i]=1+(i*131+23)%(nv-1);
 std::vector<double> p[2],d[2];std::vector<float> logits[2];auto ms=[](auto x,auto y){return std::chrono::duration<double,std::milli>(y-x).count();};
 for(int r=0;r<=6;r++)for(int j=0;j<2;j++){int on=(r+j)%2;llama_memory_clear(llama_get_memory(ctx),true);phase(on&&r?1:0);auto t0=Clock::now();if(llama_decode(ctx,llama_batch_get_one(pre.data(),32)))throw std::runtime_error("prefill");auto t1=Clock::now();phase(on&&r?2:0);for(auto& id:dec)if(llama_decode(ctx,llama_batch_get_one(&id,1)))throw std::runtime_error("decode");auto t2=Clock::now();phase(0);auto *l=llama_get_logits_ith(ctx,-1);logits[on].assign(l,l+nv);if(r){p[on].push_back(ms(t0,t1));d[on].push_back(ms(t1,t2));}}
 double err=0;for(int i=0;i<nv;i++)err=std::max(err,std::abs(double(logits[0][i])-logits[1][i]));for(int on=0;on<2;on++)for(int k=0;k<2;k++){auto v=k?d[on]:p[on];std::sort(v.begin(),v.end());std::cout<<"profile="<<on<<" phase="<<(k?"decode16":"prefill32")<<" median_ms="<<(v[2]+v[3])/2<<" samples_ms=";for(auto x:(k?d[on]:p[on]))std::cout<<x<<',';std::cout<<" max_logit_diff="<<err<<'\n';}dump();llama_free(ctx);llama_model_free(m);llama_backend_free();dlclose(lib);
 } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

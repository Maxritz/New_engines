// Same model, context, tokens, single CPU thread and F32 KV; no callbacks.
#include "engine/falcon_h1_model.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){try{if(argc!=2)throw std::runtime_error("usage: falcon_h1_decode_bench MODEL");llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* lm=llama_model_load_from_file(argv[1],mp);if(!lm)throw std::runtime_error("llama load");auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=1;cp.n_threads_batch=1;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;auto* lc=llama_init_from_model(lm,cp);if(!lc)throw std::runtime_error("context");engine::cpu::FalconH1Model native(argv[1],64,2ull<<30);
 auto run=[&](bool ours,int round){if(ours)native.reset();else llama_memory_clear(llama_get_memory(lc),true);auto start=std::chrono::steady_clock::now();for(int t=0;t<8;++t){llama_token token=1+t*17;if(ours){auto x=native.decode(token);if(x.empty())throw std::runtime_error("native output");}else{auto batch=llama_batch_get_one(&token,1);if(llama_decode(lc,batch))throw std::runtime_error("llama decode");}}auto end=std::chrono::steady_clock::now();std::cout<<(ours?"native":"llama")<<" round="<<round<<" tokens=8 ms="<<std::chrono::duration<double,std::milli>(end-start).count()<<'\n';};
 run(true,0);run(false,0);for(int i=1;i<=3;++i){if(i%2){run(true,i);run(false,i);}else{run(false,i);run(true,i);}}llama_free(lc);llama_model_free(lm);llama_backend_free();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

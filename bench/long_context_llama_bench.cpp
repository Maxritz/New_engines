// Trained-model context workload: FP32 KV, all final logits. Quantized llama.cpp
// reference is a performance/observational comparison, NOT an F32 oracle.
#include "engine/llama_model.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){try{
 if(argc!=4)throw std::invalid_argument("usage: long_context_llama_bench MODEL CONTEXT CHUNK");
 const auto n=std::stoul(argv[2]),chunk=std::stoul(argv[3]);if(n<2 || chunk<1 || chunk>n || n>32768)throw std::invalid_argument("invalid dimensions");
 std::vector<std::int32_t> tokens(n);std::vector<float> ours;double engine_ms=0;
 {
  engine::cpu::LlamaModel engine(argv[1],n,512ull<<20);engine.set_threads(2);
  for(std::size_t i=0;i<n;++i)tokens[i]=1+(i*131+17)%(engine.vocab_size()-1);
  auto start=Clock::now();for(std::size_t i=0;i<n;){auto count=std::min(chunk,n-i);std::vector<std::int32_t> part(tokens.begin()+i,tokens.begin()+i+count);ours=engine.prefill(part,i+count==n);i+=count;std::cerr<<"engine_progress="<<i<<'/'<<n<<std::endl;}
  engine_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
 }
 llama_log_set([](ggml_log_level l,const char* s,void*){if(l>=GGML_LOG_LEVEL_ERROR)std::cerr<<s;},nullptr);
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* m=llama_model_load_from_file(argv[1],mp);if(!m)throw std::runtime_error("reference model");
 auto cp=llama_context_default_params();cp.n_ctx=n;cp.n_batch=chunk;cp.n_ubatch=chunk;cp.n_threads=2;cp.n_threads_batch=2;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;auto* ctx=llama_init_from_model(m,cp);if(!ctx)throw std::runtime_error("reference context");
 if(llama_n_ctx_seq(ctx)!=n)throw std::runtime_error("reference context differs");
 auto start=Clock::now();for(std::size_t i=0;i<n;){auto count=std::min(chunk,n-i);auto b=llama_batch_get_one(tokens.data()+i,static_cast<int32_t>(count));if(llama_decode(ctx,b))throw std::runtime_error("reference decode");i+=count;std::cerr<<"reference_progress="<<i<<'/'<<n<<std::endl;}
 auto ref_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();auto* ref=llama_get_logits_ith(ctx,-1);if(!ref)throw std::runtime_error("missing logits");
 double max=0,squared=0,denom=0;for(std::size_t i=0;i<ours.size();++i){double x=ours[i],y=ref[i];if(!std::isfinite(x)||!std::isfinite(y))throw std::runtime_error("nonfinite logits");auto d=x-y;max=std::max(max,std::abs(d));squared+=d*d;denom+=y*y;}
 const auto a=std::max_element(ours.begin(),ours.end())-ours.begin(),b=std::max_element(ref,ref+ours.size())-ref;
 std::cout<<"context="<<n<<" chunk="<<chunk<<" threads=2 KV=F32 flash=off reference=quantized logits="<<ours.size()<<" engine_ms="<<engine_ms<<" llama_ms="<<ref_ms<<" max_abs="<<max<<" relative_rms="<<std::sqrt(squared/denom)<<" engine_top1="<<a<<" llama_top1="<<b<<'\n';
 llama_free(ctx);llama_model_free(m);llama_backend_free();
}catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}}

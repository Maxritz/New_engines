// Optional real-model prefill/continuation comparison against F32 llama.cpp.
#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){try{
 if(argc!=3){std::cerr<<"usage: qwen3_moe_prefill_compare MODEL F32_ORACLE\n";return 2;}
 auto meta=engine::gguf::inspect(argv[2]);for(const auto& t:meta.tensors)if(t.type!=0)throw std::runtime_error("reference must be F32");
 engine::cpu::LlamaModel model(argv[1],64,512ull<<20);model.set_threads(2);
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* ref=llama_model_load_from_file(argv[2],mp);if(!ref)throw std::runtime_error("reference load");
 auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=2;cp.n_threads_batch=2;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;auto* ctx=llama_init_from_model(ref,cp);if(!ctx)throw std::runtime_error("reference context");
 std::size_t values=0,failures=0;double maxerr=0;auto check=[&](const std::vector<float>& got){auto* r=llama_get_logits_ith(ctx,-1);if(!r)throw std::runtime_error("reference logits");for(std::size_t j=0;j<got.size();++j){double d=std::abs(double(got[j])-r[j]);if(!std::isfinite(got[j])||!std::isfinite(r[j])||d>0.0005+0.0002*std::abs(double(r[j])))++failures;maxerr=std::max(maxerr,d);++values;}};
 for(auto mode:{engine::cpu::PrefillAttention::Strided,engine::cpu::PrefillAttention::TiledOnline})for(int len:{2,8,16})for(int prefix:{0,1}){
  model.reset();model.set_prefill_attention(mode);llama_memory_clear(llama_get_memory(ctx),true);std::vector<std::int32_t> ids;for(int i=0;i<len;++i)ids.push_back(1+(i*97+17)%(model.vocab_size()-1));
  if(prefix){std::int32_t token=23;auto p=model.decode(token);auto b=llama_batch_get_one(&token,1);if(llama_decode(ctx,b))throw std::runtime_error("reference prefix");check(p);}
  auto got=model.prefill(ids);auto b=llama_batch_get_one(ids.data(),ids.size());if(llama_decode(ctx,b))throw std::runtime_error("reference prefill");check(got);
  std::int32_t token=42;auto next=model.decode(token);b=llama_batch_get_one(&token,1);if(llama_decode(ctx,b))throw std::runtime_error("reference decode");check(next);
 }
 std::cout<<"cases=30 values="<<values<<" max_abs="<<maxerr<<" failures="<<failures<<" atol=0.0005 rtol=0.0002 reference=F32 flash=off KV=F32\n";
 llama_free(ctx);llama_model_free(ref);llama_backend_free();return failures?1:0;
}catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<'\n';return 2;}}

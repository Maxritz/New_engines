// Compare every token's batched prefill logits with an independently
// dequantized F32 llama.cpp, including prefix and post-rewind replay.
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
 if(argc!=3)throw std::invalid_argument("usage: prefill_all_llama_compare ENGINE ORACLE_F32");
 for(const auto& t:engine::gguf::inspect(argv[2]).tensors)if(t.type!=0)throw std::runtime_error("oracle must be F32");
 engine::cpu::LlamaModel model(argv[1],64,512ull<<20);model.set_threads(2);
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* m=llama_model_load_from_file(argv[2],mp);if(!m)throw std::runtime_error("reference load");
 auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=2;cp.n_threads_batch=2;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;auto* ctx=llama_init_from_model(m,cp);if(!ctx)throw std::runtime_error("reference context");
 std::size_t values=0,fail=0,cases=0;double maxerr=0;
 for(auto mode:{engine::cpu::PrefillAttention::Strided,engine::cpu::PrefillAttention::TiledOnline})for(int n:{2,4,8})for(bool prefix:{false,true}){
  model.reset();model.set_prefill_attention(mode);llama_memory_clear(llama_get_memory(ctx),true);
  if(prefix){llama_token tok=23;model.decode(tok);auto b=llama_batch_get_one(&tok,1);if(llama_decode(ctx,b))throw std::runtime_error("reference prefix");}
  std::vector<std::int32_t> ids(n);for(int i=0;i<n;++i)ids[i]=1+(i*97+17)%(model.vocab_size()-1);
  auto out=model.prefill_all_logits(ids);if(out.size()!=ids.size()*model.vocab_size())throw std::runtime_error("output size");
  auto b=llama_batch_get_one(ids.data(),int32_t(ids.size()));std::vector<int8_t> want(ids.size(),1);b.logits=want.data();if(llama_decode(ctx,b))throw std::runtime_error("reference prefill");
  for(int i=0;i<n;++i){const float* ref=llama_get_logits_ith(ctx,i);if(!ref)throw std::runtime_error("missing reference logits");for(std::size_t j=0;j<model.vocab_size();++j){const double a=out[std::size_t(i)*model.vocab_size()+j],v=ref[j],d=std::abs(a-v);if(!std::isfinite(a)||!std::isfinite(v)||d>0.0005+0.0002*std::abs(v))++fail;maxerr=std::max(maxerr,d);++values;}}
  auto keep=std::size_t(prefix)+n/2;model.rewind(keep);if(!llama_memory_seq_rm(llama_get_memory(ctx),0,static_cast<llama_pos>(keep),-1))throw std::runtime_error("reference rewind");
  std::int32_t tok=42;auto got=model.decode(tok);b=llama_batch_get_one(&tok,1);if(llama_decode(ctx,b))throw std::runtime_error("reference replay");const float* ref=llama_get_logits_ith(ctx,-1);
  for(std::size_t j=0;j<got.size();++j){double d=std::abs(double(got[j])-ref[j]);if(!std::isfinite(got[j])||!std::isfinite(ref[j])||d>0.0005+0.0002*std::abs(double(ref[j])))++fail;maxerr=std::max(maxerr,d);++values;}++cases;
 }
 std::cout<<"cases="<<cases<<" values="<<values<<" max_abs="<<maxerr<<" failures="<<fail<<" reference=F32 KV=F32 flash=off\n";llama_free(ctx);llama_model_free(m);llama_backend_free();return fail?1:0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}}

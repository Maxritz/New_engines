// Optional integration test against the same llama.cpp API without the adapter.
#include "engine/llama_compat.h"
#include <llama.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
int main(int argc,char** argv){
 try{
  if(argc!=2){std::cerr<<"usage: llama_compat_model_test MODEL\n";return 2;}
  engine::LlamaCompatOptions o;o.context=64;o.batch=32;o.threads=2;
  engine::LlamaCompat adapted(argv[1],o);
  auto mp=llama_model_default_params();mp.n_gpu_layers=0;
  std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
  if(!model)throw std::runtime_error("direct model load failed");
  auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=32;cp.n_ubatch=32;cp.n_seq_max=1;cp.n_threads=2;cp.n_threads_batch=2;
  cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
  std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
  if(!ctx)throw std::runtime_error("direct context load failed");
  std::size_t pos=0,checked=0;double max_error=0;
  auto compare=[&](const std::vector<int32_t>& ids){
    auto got=adapted.prefill(ids);
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> b(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    if(!b)throw std::runtime_error("batch allocation failed");
    for(std::size_t i=0;i<ids.size();++i){int idx=llama_batch_ext_add_token(b.get(),0,ids[i]);llama_pos p=pos+i;
      if(idx<0 || !llama_batch_ext_set_pos(b.get(),idx,&p) || !llama_batch_ext_set_output_logits(b.get(),idx,i+1==ids.size()))throw std::runtime_error("direct batch failure");}
    if(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,b.get())!=0)throw std::runtime_error("direct process failure");
    const float* expected=llama_get_logits_ith(ctx.get(),-1);if(!expected)throw std::runtime_error("missing direct logits");
    for(std::size_t i=0;i<got.size();++i){double d=std::abs(double(got[i])-expected[i]);max_error=std::max(max_error,d);
      if(!std::isfinite(got[i]) || !std::isfinite(expected[i]) || d>1e-6)throw std::runtime_error("direct logit mismatch");++checked;}
    pos+=ids.size();if(adapted.position()!=pos)throw std::runtime_error("position mismatch");
  };
  for(int round=0;round<2;++round){
    adapted.reset();llama_memory_clear(llama_get_memory(ctx.get()),true);pos=0;
    compare({1,2,3,4,5,6,7});for(int i=0;i<8;++i)compare({int32_t(1+(i*17+9)%(adapted.vocab_size()-1))});
    bool failed=false;try{adapted.decode(int32_t(adapted.vocab_size()));}catch(const std::invalid_argument&){failed=true;}
    if(!failed || adapted.position()!=pos)throw std::runtime_error("invalid token changed state");
    compare({3});
  }
  bool failed=false;try{adapted.prefill({});}catch(const std::invalid_argument&){failed=true;}if(!failed)throw std::runtime_error("empty batch accepted");
  const auto saved=adapted.position();
  failed=false;try{adapted.prefill(std::vector<std::int32_t>(33,1));}catch(const std::invalid_argument&){failed=true;}
  if(!failed || adapted.position()!=saved)throw std::runtime_error("oversized batch changed state");
  failed=false;try{adapted.prefill(std::vector<std::int32_t>(64-saved+1,1));}catch(const std::invalid_argument&){failed=true;}
  if(!failed || adapted.position()!=saved)throw std::runtime_error("over-capacity batch changed state");
  auto bad=o;bad.batch=bad.context+1;
  failed=false;try{engine::LlamaCompat invalid(argv[1],bad);}catch(const std::invalid_argument&){failed=true;}
  if(!failed)throw std::runtime_error("invalid options accepted");
  compare({4});
  while(pos<64){const auto n=std::min<std::size_t>(32,64-pos);compare(std::vector<std::int32_t>(n,1));}
  failed=false;try{adapted.decode(1);}catch(const std::invalid_argument&){failed=true;}
  if(!failed || adapted.position()!=64)throw std::runtime_error("context limit not enforced");
  adapted.reset();llama_memory_clear(llama_get_memory(ctx.get()),true);pos=0;compare({1});
  std::cout<<"logits_checked="<<checked<<" max_abs="<<max_error<<" reset_and_invalid_token=pass\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

// One engine per process: cold-ish load, prefill+argmax, process peak RSS.
// RSS includes runtime and shared-library pages; OS page cache is not controlled.
#include "engine/llama_model.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/resource.h>
#endif
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
int main(int argc,char** argv){try{
 if(argc!=7)throw std::invalid_argument("usage: cpu_isolated_baseline engine|llama MODEL CONTEXT PREFILL THREADS MAX_WEIGHT_MIB");
 const std::string mode=argv[1];if(mode!="engine" && mode!="llama")throw std::invalid_argument("invalid mode");
 auto parse=[](const char* s){std::string v=s;std::size_t end=0;auto n=std::stoul(v,&end);if(end!=v.size()||!n||n>1048576)throw std::invalid_argument("invalid size");return n;};
 auto context=parse(argv[3]),prefix=parse(argv[4]),threads=parse(argv[5]),weight_mib=parse(argv[6]);if(prefix>context||threads>64)throw std::invalid_argument("invalid workload");
 std::size_t vocab=0;std::int64_t top=-1;double load=0,prefill=0;
 if(mode=="engine"){
  auto start=Clock::now();engine::cpu::LlamaModel m(argv[2],context,weight_mib*1024ull*1024ull);m.set_threads(threads);auto loaded=Clock::now();
  vocab=m.vocab_size();if(vocab<4)throw std::runtime_error("vocabulary too small");std::vector<std::int32_t> ids(prefix);for(std::size_t i=0;i<prefix;++i)ids[i]=1+((i*97+17)%(vocab-1));
  auto begin=Clock::now();auto logits=m.prefill(ids);top=std::max_element(logits.begin(),logits.end())-logits.begin();auto end=Clock::now();load=ms(start,loaded);prefill=ms(begin,end);
 }else{
  llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::cerr<<s;},nullptr);
  auto start=Clock::now();llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* m=llama_model_load_from_file(argv[2],mp);if(!m)throw std::runtime_error("reference model load failed");
  auto cp=llama_context_default_params();cp.n_ctx=context;cp.n_batch=context;cp.n_ubatch=context;cp.n_threads=threads;cp.n_threads_batch=threads;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
  auto* ctx=llama_init_from_model(m,cp);if(!ctx)throw std::runtime_error("reference context failed");if(llama_n_ctx_seq(ctx)!=context)throw std::runtime_error("reference context differs");auto loaded=Clock::now();
  vocab=llama_vocab_n_tokens(llama_model_get_vocab(m));if(vocab<4)throw std::runtime_error("vocabulary too small");std::vector<llama_token> ids(prefix);for(std::size_t i=0;i<prefix;++i)ids[i]=1+((i*97+17)%(vocab-1));
  auto begin=Clock::now();auto b=llama_batch_get_one(ids.data(),ids.size());if(llama_decode(ctx,b))throw std::runtime_error("reference prefill failed");auto* logits=llama_get_logits_ith(ctx,-1);if(!logits)throw std::runtime_error("missing logits");top=std::max_element(logits,logits+vocab)-logits;auto end=Clock::now();load=ms(start,loaded);prefill=ms(begin,end);
  llama_free(ctx);llama_model_free(m);llama_backend_free();
 }
 std::cout<<"mode="<<mode<<" context="<<context<<" prefix="<<prefix<<" threads="<<threads<<" vocab="<<vocab<<" load_and_init_ms="<<load<<" prefill_argmax_ms="<<prefill<<" first_token="<<top;
#if defined(__linux__)
 struct rusage usage{};if(getrusage(RUSAGE_SELF,&usage))throw std::runtime_error("getrusage failed");std::cout<<" process_peak_rss_kib="<<usage.ru_maxrss;
#else
 std::cout<<" process_peak_rss_kib=unavailable";
#endif
 std::cout<<" model_load_page_cache=uncontrolled ttft_excludes_tokenization_and_io=true\n";
}catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}}

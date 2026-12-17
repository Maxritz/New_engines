// Optional comparison with a separately built, pinned llama.cpp reference.
// The reference executes its own per-weight-type activation quantization;
// The engine also tests a partial in-engine ggml-style activation mode.
#include "engine/llama_model.h"
#include "engine/tokenizer.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <string>
#include <iostream>
#include <stdexcept>
#include <vector>
static double nll(const float* p,std::size_t n,int token){const float m=*std::max_element(p,p+n);double s=0;for(std::size_t i=0;i<n;++i)s+=std::exp(double(p[i])-m);return m+std::log(s)-p[token];}
struct Stats {double max=0,sum=0,nll=0;std::size_t count=0,top1=0,values=0;};
int main(int argc,char** argv){if((argc!=3 && argc!=4) || (std::string(argv[2])!="--flash" && std::string(argv[2])!="--no-flash")){std::cerr<<"usage: ggml_flash_quality MODEL --flash|--no-flash [UTF8_TEXT_FILE]\n";return 2;}try{
 engine::cpu::LlamaModel fp(argv[1],64,512ull<<20),q8(argv[1],64,512ull<<20),g8(argv[1],64,512ull<<20),fast(argv[1],64,512ull<<20),ffn(argv[1],64,512ull<<20);q8.set_q8_activations(true);g8.set_ggml_q8_activations(true);fast.set_ggml_q8_activations(true);if(!fast.set_integer_q8_head(true))throw std::runtime_error("integer head unsupported");ffn.set_ggml_q8_activations(true);if(!ffn.set_integer_q8_head(true))throw std::runtime_error("integer head unsupported");bool have_ffn=ffn.set_integer_iq4_ffn(true);bool have_qkv=ffn.set_integer_iq4_qkv(true);ffn.set_q4k_scale_cache(true);bool have_q5=ffn.set_integer_q5_attention(true);std::cout<<"q5_attention_active="<<have_q5<<" bytes="<<ffn.integer_q5_attention_bytes()<<"\n";std::cout<<"iq4_qkv_active="<<have_qkv<<" bytes="<<ffn.integer_iq4_qkv_bytes()<<"\n";
 llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* model=llama_model_load_from_file(argv[1],mp);if(!model)throw std::runtime_error("reference model load failed");
 auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=1;cp.n_threads_batch=1;cp.flash_attn_type=std::string(argv[2])=="--flash"?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;
 auto* ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("reference context init failed");
 auto tokenizer=engine::SpmTokenizer::from_gguf(argv[1]);
 std::vector<std::string> passages={
  "Once upon a time, a small fox found a bright red kite in the garden. The fox ran across the field and watched it rise above the trees.",
  "The weather changed during the afternoon. Dark clouds appeared over the hills, and soon the first drops of rain fell on the road.",
  "A function receives a list of numbers and returns the largest value. It checks each element in order and keeps track of the current maximum.",
  "A family visited the library on Saturday morning. They chose books about birds, borrowed them, and read together after lunch."
 };
 if(argc==4){std::ifstream file(argv[3],std::ios::binary);if(!file)throw std::runtime_error("cannot read corpus");passages.clear();std::string line;std::size_t bytes=0;
  while(std::getline(file,line)){bytes+=line.size()+1;if(bytes>256*1024 || line.size()>4096)throw std::runtime_error("corpus size/line limit exceeded");if(!line.empty())passages.push_back(line);}
  if(!file.eof() || passages.empty())throw std::runtime_error("empty or unreadable corpus");}
 std::vector<std::vector<int>> prompts;std::size_t corpus_tokens=0;for(const auto& text:passages){auto ids=tokenizer.encode(text);corpus_tokens+=ids.size();if(corpus_tokens>8192)throw std::runtime_error("corpus token limit exceeded");for(std::size_t p=0;p<ids.size();p+=64){auto end=std::min(ids.size(),p+64);if(end-p>=2)prompts.emplace_back(ids.begin()+p,ids.begin()+end);}}
 if(prompts.empty())throw std::runtime_error("no usable corpus windows");std::cout<<"corpus_windows="<<prompts.size()<<" corpus_tokens="<<corpus_tokens<<" context_per_window=64\n";
 Stats stats[6];double ffn_max=0,ffn_sum=0,ffn_vs_head_max=0;std::size_t ffn_top=0;double packed_max=0,packed_sum=0;std::size_t packed_top=0;double ggml_ref_abs=0,ggml_ref_max=0;std::size_t ggml_ref_values=0,ggml_ref_top=0;auto v=fp.vocab_size();for(const auto& p:prompts){fp.reset();q8.reset();g8.reset();fast.reset();ffn.reset();llama_memory_clear(llama_get_memory(ctx),true);
  for(std::size_t i=0;i+1<p.size();++i){auto a=fp.decode(p[i]);auto b=q8.decode(p[i]);auto c=g8.decode(p[i]);auto f=fast.decode(p[i]);auto g=ffn.decode(p[i]);llama_token token=p[i];if(llama_decode(ctx,llama_batch_get_one(&token,1)))throw std::runtime_error("llama decode failed");const float* ref=llama_get_logits_ith(ctx,-1);if(!ref)throw std::runtime_error("no reference logits");
   for(std::size_t j=0;j<v;++j)ffn_vs_head_max=std::max(ffn_vs_head_max,std::abs(double(f[j])-g[j]));
   ffn_top+=std::max_element(c.begin(),c.end())-c.begin()==std::max_element(g.begin(),g.end())-g.begin();
   for(std::size_t j=0;j<v;++j){double d=std::abs(double(c[j])-g[j]);ffn_sum+=d;ffn_max=std::max(ffn_max,d);}
   packed_top+=std::max_element(c.begin(),c.end())-c.begin()==std::max_element(f.begin(),f.end())-f.begin();
   for(std::size_t j=0;j<v;++j){double d=std::abs(double(c[j])-f[j]);packed_sum+=d;packed_max=std::max(packed_max,d);}
   ggml_ref_top+=std::max_element(c.begin(),c.end())-c.begin()==std::max_element(ref,ref+v)-ref;
   for(std::size_t j=0;j<v;++j){double d=std::abs(double(c[j])-ref[j]);ggml_ref_abs+=d;ggml_ref_max=std::max(ggml_ref_max,d);++ggml_ref_values;}
   for(std::size_t j=0;j<v;++j)if(!std::isfinite(a[j])||!std::isfinite(b[j])||!std::isfinite(c[j])||!std::isfinite(f[j])||!std::isfinite(g[j])||!std::isfinite(ref[j]))throw std::runtime_error("non-finite quality logits");
   auto base=std::max_element(a.begin(),a.end())-a.begin();const float* outputs[6]={a.data(),b.data(),c.data(),f.data(),g.data(),ref};
   for(int mode=0;mode<6;++mode){auto& s=stats[mode];s.count++;s.nll+=nll(outputs[mode],v,p[i+1]);s.top1+=std::max_element(outputs[mode],outputs[mode]+v)-outputs[mode]==base;
    for(std::size_t j=0;j<v;++j){double d=std::abs(double(a[j])-outputs[mode][j]);s.max=std::max(s.max,d);s.sum+=d;++s.values;}}
  }
 }
 for(int m=0;m<6;++m){const auto&s=stats[m];std::cout<<std::setprecision(9)<<"mode="<<(m==0?"engine-fp32":m==1?"engine-q8-experimental":m==2?"engine-ggml-q8-partial":m==3?"engine-ggml-integer-head":m==4?"engine-ggml-integer-ffn":"llama-ggml-reference")<<" positions="<<s.count<<" top1_vs_engine_fp32="<<s.top1<<" max_abs="<<s.max<<" mean_abs="<<s.sum/s.values<<" mean_nll="<<s.nll/s.count<<" nll_delta_vs_engine_fp32="<<(s.nll-stats[0].nll)/s.count<<'\n';}
 std::cout<<"integer_ffn_vs_head_max="<<ffn_vs_head_max<<'\n';
 std::cout<<"integer_ffn_vs_original active="<<have_ffn<<" max_abs="<<ffn_max<<" mean_abs="<<ffn_sum/ggml_ref_values<<" top1="<<ffn_top<<"/"<<stats[2].count<<'\n';
 std::cout<<"integer_head_vs_original max_abs="<<packed_max<<" mean_abs="<<packed_sum/ggml_ref_values<<" top1="<<packed_top<<"/"<<stats[2].count<<'\n';
 std::cout<<"partial_ggml_vs_llama max_abs="<<ggml_ref_max<<" mean_abs="<<ggml_ref_abs/ggml_ref_values<<" top1="<<ggml_ref_top<<"/"<<stats[2].count<<'\n';
 llama_free(ctx);llama_model_free(model);llama_backend_free();
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

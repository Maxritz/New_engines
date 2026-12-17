// Correctness gate: scalar FP32 engine vs pinned llama.cpp on the SAME F32
// dequantized weights (or quantized engine weights with equivalent F32 oracle).
// Callback splits reference graph; this tool must never be used for timing.
#include "engine/cpu.h"
#include "engine/gguf.h"
#include "engine/llama_model.h"
#include "engine/tensor.h"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
struct Capture {std::map<std::string,std::vector<float>> engine,ref;std::string error;};
static void observe(void* arg,const char* name,size_t layer,const float* data,size_t n){auto& c=*static_cast<Capture*>(arg);std::string key=name;if(layer!=size_t(-1))key+="-"+std::to_string(layer);if(!c.engine.emplace(key,std::vector<float>(data,data+n)).second)throw std::runtime_error("duplicate engine stage "+key);}
static bool reference(ggml_tensor* t,bool ask,void* arg){auto& c=*static_cast<Capture*>(arg);std::string key=t->name;if(t->op==GGML_OP_MUL_MAT && key.rfind("ffn_out-",0)==0)key.replace(0,7,"ffn_down");auto it=c.engine.find(key);if(it==c.engine.end())return false;if(ask)return true;
 try {if(t->type!=GGML_TYPE_F32)throw std::runtime_error(std::string("non-F32 stage ")+t->name);auto n=it->second.size();auto total=ggml_nelements(t);if(!n||total<static_cast<int64_t>(n)||total%static_cast<int64_t>(n))throw std::runtime_error(std::string("invalid stage size ")+t->name+" expected="+std::to_string(n)+" got="+std::to_string(total));
  std::vector<unsigned char> raw(ggml_nbytes(t));ggml_backend_tensor_get(t,raw.data(),0,raw.size());std::vector<float> v(n);
  for(size_t i=0;i<n;i++){uint64_t index=uint64_t(total)-n+i,offset=0;for(int d=0;d<4;d++){offset+=(index%t->ne[d])*t->nb[d];index/=t->ne[d];}if(offset+sizeof(float)>raw.size())throw std::runtime_error("invalid tensor stride");std::memcpy(&v[i],raw.data()+offset,sizeof(float));}
  c.ref[key]=std::move(v); // Q/K names occur before and after RoPE; retain the last execution.
 }catch(const std::exception& e){c.error=e.what();}return true;}
int main(int argc,char**argv){try{
 if(argc<3 || argc>6){std::cerr<<"usage: scalar_intermediate_llama_compare ENGINE.gguf REFERENCE_F32.gguf [--optimized] [--fused] [--spin]\n";return 2;}
 bool optimized=false,fused=false,spin=false;for(int i=3;i<argc;++i){if(std::string(argv[i])=="--optimized" && !optimized)optimized=true;else if(std::string(argv[i])=="--fused" && !fused)fused=true;else if(std::string(argv[i])=="--spin" && !spin)spin=true;else throw std::invalid_argument("unknown or duplicate flag");}
const bool is_scalar=std::string(engine::cpu::backend_name())=="scalar";
 if(!optimized && !is_scalar)throw std::runtime_error("requires ENGINE_FORCE_SCALAR build unless --optimized is explicit");
 if(optimized && is_scalar)throw std::runtime_error("--optimized requires a non-scalar build");
 std::cout<<"engine_backend="<<engine::cpu::backend_name()<<" fused="<<fused<<" activation=FP32 reference_weights=F32 flash=disabled\n";
 auto meta=engine::gguf::inspect(argv[2]);for(const auto&t:meta.tensors)if(t.type!=0)throw std::runtime_error("oracle weights must all be F32");
 // Verify every decoded matrix value against the independently dequantized
 // oracle file, not just the rows touched by inference. Converter uses ggml.
 auto source_meta=engine::gguf::inspect(argv[1]);std::size_t checked_weights=0;
 for(const auto& source:source_meta.tensors){if(source.dimensions.size()!=2 && source.dimensions.size()!=3)continue;
   auto it=std::find_if(meta.tensors.begin(),meta.tensors.end(),[&](const auto& x){return x.name==source.name;});
   if(it==meta.tensors.end() || it->dimensions!=source.dimensions || it->type!=0)throw std::runtime_error("oracle tensor mismatch: "+source.name);
   auto ad=engine::gguf::read_tensor(argv[1],source.name,512ull<<20);
   auto bd=engine::gguf::read_tensor(argv[2],source.name,512ull<<20);
   if(source.dimensions.size()==3){
     if(source.dimensions[1]>std::numeric_limits<std::uint64_t>::max()/source.dimensions[2])throw std::runtime_error("expert dimensions overflow");
     ad.descriptor.dimensions={source.dimensions[0],source.dimensions[1]*source.dimensions[2]};
     bd.descriptor.dimensions=ad.descriptor.dimensions;
   }
   engine::cpu::Matrix a(std::move(ad));
   engine::cpu::Matrix b(std::move(bd));
   std::vector<float> av(a.cols()),bv(b.cols());for(size_t r=0;r<a.rows();++r){a.row(r,av.data());b.row(r,bv.data());for(size_t i=0;i<a.cols();++i){if(!std::isfinite(av[i]) || !std::isfinite(bv[i]) || std::abs(double(av[i])-bv[i])>1e-6*std::max(1.,std::abs(double(bv[i]))))throw std::runtime_error("dequantized weight mismatch: "+source.name);++checked_weights;}}
 }
 std::cout<<"independent_weight_values="<<checked_weights<<"\n";if(!checked_weights)throw std::runtime_error("no matrix weights checked");
 bool moe=false;for(const auto& kv:meta.metadata)if(kv.key=="llama.expert_count")moe=std::get<std::uint64_t>(kv.typed_value)!=0;
 size_t layers=0;for(const auto& kv:meta.metadata)if(kv.key=="llama.block_count")layers=std::get<std::uint64_t>(kv.typed_value);if(!layers)throw std::runtime_error("missing layer count");
 engine::cpu::LlamaModel ours(argv[1],64,512ull<<20), sequential(argv[1],64,512ull<<20);Capture c;if(spin){ours.set_pool_spin_iterations(512);ours.set_threads(2);}if(fused){ours.set_threads(2);ours.set_fused_ffn(true);ours.set_fused_qkv(true);ours.set_decode_ffn_parallel(true);ours.set_decode_ffn_tile_activation(true);}ours.set_tensor_observer(observe,&c);ours.set_observe_all_prefill_tokens(true);llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto*m=llama_model_load_from_file(argv[2],mp);if(!m)throw std::runtime_error("reference model");auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=1;cp.n_threads_batch=1;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.cb_eval=reference;cp.cb_eval_user_data=&c;auto*ctx=llama_init_from_model(m,cp);if(!ctx)throw std::runtime_error("reference context");
 constexpr double atol=0.0005,rtol=0.0002;int runs=0;double globalmax=0;size_t total_values=0,failed=0;
 auto compare=[&](const std::string& case_name,const std::vector<float>& output){
   if(!c.error.empty())throw std::runtime_error(c.error);
   std::vector<const char*> names={"attn_norm","Qcur","Kcur","Vcur","attn_out","ffn_inp","ffn_norm"};
   if(moe)names.push_back("ffn_moe_out");else for(const char* name:{"ffn_gate","ffn_up","ffn_swiglu","ffn_down"})names.push_back(name);
   names.push_back("l_out");
   if(c.engine.size()!=layers*names.size()+2)throw std::runtime_error("wrong engine tensor count");
   for(size_t layer=0;layer<layers;layer++)for(const char* name:names){auto key=std::string(name)+"-"+std::to_string(layer);if(!c.engine.count(key))throw std::runtime_error("missing engine tensor: "+key);}
   for(const auto& [key,a]:c.engine){auto it=c.ref.find(key);if(it==c.ref.end())throw std::runtime_error("missing reference tensor: "+key);auto& b=it->second;if(a.size()!=b.size())throw std::runtime_error("size mismatch: "+key);double max=0,mae=0,sq=0;size_t bad=0,at=0;
    for(size_t i=0;i<a.size();i++){if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("nonfinite "+key);double d=std::abs(double(a[i])-b[i]);mae+=d;sq+=d*d;if(d>max){max=d;at=i;}if(d>atol+rtol*std::abs(double(b[i])))bad++;}
    std::cout<<"case="<<case_name<<" tensor="<<key<<" count="<<a.size()<<" max_abs="<<max<<" mean_abs="<<mae/a.size()<<" rmse="<<std::sqrt(sq/a.size())<<" worst_index="<<at<<" failures="<<bad<<'\n';globalmax=std::max(globalmax,max);failed+=bad;total_values+=a.size();}
   const float* logits=llama_get_logits_ith(ctx,-1);if(!logits||output.size()!=ours.vocab_size())throw std::runtime_error("logits missing");for(size_t i=0;i<output.size();i++){if(!std::isfinite(logits[i])||std::abs(double(output[i])-logits[i])>atol+rtol*std::abs(double(logits[i])))failed++;}runs++;};
 auto reset=[&]{ours.reset();sequential.reset();llama_memory_clear(llama_get_memory(ctx),true);};
 auto run=[&](const std::string& name,std::vector<llama_token> ids,bool prefill){c.engine.clear();c.ref.clear();c.error.clear();auto logits=prefill?ours.prefill(ids):ours.decode(ids.at(0));std::vector<std::vector<float>> seq_logits;for(auto id:ids)seq_logits.push_back(sequential.decode(id));auto batch=llama_batch_get_one(ids.data(),ids.size());std::vector<int8_t> want(ids.size(),1);batch.logits=want.data();if(llama_decode(ctx,batch))throw std::runtime_error("llama decode");compare(name,logits);
 for(size_t i=0;i<ids.size();++i){const float* ref=llama_get_logits_ith(ctx,int(i));if(!ref)throw std::runtime_error("missing per-position reference logits");for(size_t j=0;j<ours.vocab_size();++j){float a=seq_logits[i][j],b=ref[j];if(!std::isfinite(a)||!std::isfinite(b)||std::abs(double(a)-b)>atol+rtol*std::abs(double(b)))++failed;}}
 for(size_t layer=0;layer<layers;++layer){std::vector<float> ak,av,bk,bv;ours.copy_kv_cache(layer,ak,av);sequential.copy_kv_cache(layer,bk,bv);if(ak.size()!=bk.size() || av.size()!=bv.size())throw std::runtime_error("KV size mismatch");for(size_t i=0;i<ak.size();++i){for(auto pair:{std::pair<float,float>{ak[i],bk[i]},std::pair<float,float>{av[i],bv[i]}}){if(!std::isfinite(pair.first)||!std::isfinite(pair.second)||std::abs(double(pair.first)-pair.second)>atol+rtol*std::abs(double(pair.second)))++failed;}}}
 };
 auto ids=[&](int n){std::vector<llama_token> v(n);for(int i=0;i<n;i++)v[i]=1+(i*97+17)%(ours.vocab_size()-1);return v;};
 reset();for(int i=0;i<4;i++)run("decode"+std::to_string(i),{llama_token(1+i*17)},false);
 for(int n:{2,3,8,16,32,48,60}){reset();run("prefill"+std::to_string(n),ids(n),true);run("after_prefill"+std::to_string(n),{42},false);}
 reset();for(int i=0;i<3;++i)run("prefix_decode"+std::to_string(i),{llama_token(3+i)},false);run("prefill_with_prefix32",ids(32),true);run("decode_after_mixed",{42},false);
 std::cout<<"summary cases="<<runs<<" tensors_values="<<total_values<<" max_abs="<<globalmax<<" failures="<<failed<<" atol="<<atol<<" rtol="<<rtol<<"\n";
 llama_free(ctx);llama_model_free(m);llama_backend_free();return failed?1:0;
 }catch(const std::exception&e){std::cerr<<"gate_error="<<e.what()<<'\n';return 2;}}

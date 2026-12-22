// Untimed observational trace. Compare the last position at each layer against
// llama.cpp; callbacks split its graph and must not be used to measure speed.
#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
struct Capture {std::map<std::string,std::vector<float>> actual,ref;std::string error;};
static void observe(void* arg,const char* name,size_t layer,const float* data,size_t n){auto& c=*static_cast<Capture*>(arg);std::string key=name;if(layer!=size_t(-1))key+="-"+std::to_string(layer);c.actual[key]=std::vector<float>(data,data+n);}
static bool callback(ggml_tensor* t,bool ask,void* arg){auto& c=*static_cast<Capture*>(arg);std::string key=t->name;if(t->op==GGML_OP_MUL_MAT && key.rfind("ffn_out-",0)==0)key.replace(0,7,"ffn_down");auto it=c.actual.find(key);if(it==c.actual.end())return false;if(ask)return true;
 try {if(t->type!=GGML_TYPE_F32)throw std::runtime_error("non-F32 graph stage "+key);size_t n=it->second.size();auto total=ggml_nelements(t);if(!n || total<static_cast<int64_t>(n) || total%static_cast<int64_t>(n))throw std::runtime_error("bad stage shape "+key);std::vector<unsigned char> raw(ggml_nbytes(t));ggml_backend_tensor_get(t,raw.data(),0,raw.size());std::vector<float> v(n);for(size_t i=0;i<n;i++){uint64_t idx=uint64_t(total)-n+i,off=0;for(int d=0;d<4;d++){off+=(idx%t->ne[d])*t->nb[d];idx/=t->ne[d];}if(off+sizeof(float)>raw.size())throw std::runtime_error("bad tensor stride");std::memcpy(&v[i],raw.data()+off,sizeof(float));}c.ref[key]=std::move(v);
 }catch(const std::exception& e){c.error=e.what();}return true;}
int main(int argc,char**argv){try{
 if(argc!=3 && argc!=4){std::cerr<<"usage: llama_stage_trace ENGINE.gguf REFERENCE.gguf [--check-f32]\n";return 2;}
 const bool check=argc==4;if(check && std::string(argv[3])!="--check-f32")throw std::invalid_argument("unknown option");
 const auto metadata=engine::gguf::inspect(argv[1]);std::size_t layers=0;std::string arch;
 for(const auto& kv:metadata.metadata){if(kv.key=="general.architecture")arch=std::get<std::string>(kv.typed_value);if(kv.key=="llama.block_count")layers=std::get<std::uint64_t>(kv.typed_value);}
 if(arch!="llama" || !layers)throw std::runtime_error("trace currently requires dense llama metadata");
 if(check)for(const auto& t:engine::gguf::inspect(argv[2]).tensors)if(t.type!=0)throw std::runtime_error("F32 gate requires F32 oracle weights");size_t failures=0, compared=0, argmax_mismatches=0;
 engine::cpu::LlamaModel model(argv[1],256,512ull<<20);model.set_threads(2);Capture c;model.set_tensor_observer(observe,&c);
 llama_log_set([](ggml_log_level l,const char*s,void*){if(l==GGML_LOG_LEVEL_ERROR)std::cerr<<s;},nullptr);llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto*m=llama_model_load_from_file(argv[2],mp);if(!m)throw std::runtime_error("reference load failed");auto cp=llama_context_default_params();cp.n_ctx=256;cp.n_batch=256;cp.n_ubatch=256;cp.n_threads=2;cp.n_threads_batch=2;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.cb_eval=callback;cp.cb_eval_user_data=&c;auto*ctx=llama_init_from_model(m,cp);if(!ctx || llama_n_ctx_seq(ctx)!=256)throw std::runtime_error("reference context failed");if(size_t(llama_vocab_n_tokens(llama_model_get_vocab(m)))!=model.vocab_size())throw std::runtime_error("vocab mismatch");
 auto compare=[&](int pos,const std::vector<float>& out){if(!c.error.empty())throw std::runtime_error(c.error);
 const char* required[]={"attn_norm","Qcur","Kcur","Vcur","attn_out","ffn_inp","ffn_norm","ffn_gate","ffn_up","ffn_swiglu","ffn_down","l_out"};
 for(std::size_t layer=0;layer<layers;++layer)for(const char* name:required){auto key=std::string(name)+"-"+std::to_string(layer);if(!c.actual.count(key)||!c.ref.count(key))throw std::runtime_error("missing stage "+key);}
 for(const char* key:{"result_norm","result_output"})if(!c.actual.count(key)||!c.ref.count(key))throw std::runtime_error(std::string("missing stage ")+key);
 for(auto& [key,a]:c.actual){auto it=c.ref.find(key);if(it==c.ref.end())throw std::runtime_error("missing reference stage "+key);auto& b=it->second;double mx=0,ss=0;for(size_t i=0;i<a.size();++i){if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("non-finite stage");double d=double(a[i])-b[i];if(std::abs(d)>0.0005+0.0002*std::abs(double(b[i])))++failures;++compared;mx=std::max(mx,std::abs(d));ss+=d*d;}std::cout<<"position="<<pos<<" stage="<<key<<" n="<<a.size()<<" max_abs="<<mx<<" rms="<<std::sqrt(ss/a.size())<<'\n';}const float* ref=llama_get_logits_ith(ctx,-1);if(!ref)throw std::runtime_error("missing logits");auto ai=std::max_element(out.begin(),out.end())-out.begin(),bi=std::max_element(ref,ref+out.size())-ref;if(ai!=bi)++argmax_mismatches;std::cout<<"position="<<pos<<" engine_argmax="<<ai<<" reference_argmax="<<bi<<'\n';};
 std::vector<llama_token> prefix(128);for(int i=0;i<128;i++)prefix[i]=1+(i*97+17)%(model.vocab_size()-1);auto output=model.prefill(prefix);auto batch=llama_batch_get_one(prefix.data(),prefix.size());if(llama_decode(ctx,batch))throw std::runtime_error("prefill failed");compare(127,output);
 for(int i=0;i<32;++i){c.actual.clear();c.ref.clear();c.error.clear();llama_token id=1+(i*131+23)%(model.vocab_size()-1);output=model.decode(id);auto b=llama_batch_get_one(&id,1);if(llama_decode(ctx,b))throw std::runtime_error("decode failed");compare(128+i,output);}
 std::cout<<"summary compared="<<compared<<" tolerance_failures="<<failures<<" argmax_mismatches="<<argmax_mismatches<<" check_f32="<<check<<"\n";llama_free(ctx);llama_model_free(m);llama_backend_free();if(check && (failures || argmax_mismatches || !compared))return 1;
 }catch(const std::exception&e){std::cerr<<"trace_error="<<e.what()<<'\n';return 1;} }

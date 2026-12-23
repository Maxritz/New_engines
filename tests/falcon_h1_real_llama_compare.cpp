// Optional same-file native CPU Qwen3.5 vs pinned llama.cpp comparison.
// Quantized activation arithmetic differs; diagnostics do not assert parity.
#include "engine/falcon_h1_model.h"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
struct Capture{std::map<std::string,std::vector<float>> native,ref;std::string error;};
static void capture(void* u,const char* name,std::size_t layer,const float* p,std::size_t n){auto& c=*static_cast<Capture*>(u);std::string key=name;if(layer!=std::size_t(-1))key+="-"+std::to_string(layer);c.native[key]={p,p+n};}
static bool cb(ggml_tensor* t,bool ask,void* u){auto& c=*static_cast<Capture*>(u);std::string key=t->name;auto it=c.native.find(key);if(it==c.native.end())return false;if(ask)return true;try{if(t->type!=GGML_TYPE_F32)throw std::runtime_error("non-F32 "+key);auto n=it->second.size();if(ggml_nelements(t)<(int64_t)n)throw std::runtime_error("size "+key);std::vector<unsigned char> raw(ggml_nbytes(t));ggml_backend_tensor_get(t,raw.data(),0,raw.size());auto& v=c.ref[key];v.resize(n);for(size_t i=0;i<n;++i){auto ix=i;size_t off=0;for(int j=0;j<4;++j){off+=(ix%t->ne[j])*t->nb[j];ix/=t->ne[j];}if(off+4>raw.size())throw std::runtime_error("stride "+key);std::memcpy(&v[i],raw.data()+off,4);}}catch(const std::exception& e){c.error=e.what();}return true;}
int main(int argc,char**argv){try{if(argc<2||argc>3)throw std::runtime_error("usage: falcon_h1_real_llama_compare MODEL [--strict] [--fp32]");const bool strict=argc==3&&std::string(argv[2])=="--strict";const bool fp32=argc==3&&std::string(argv[2])=="--fp32";if(argc==3&&!strict&&!fp32)throw std::runtime_error("invalid option");llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* model=llama_model_load_from_file(argv[1],mp);if(!model)throw std::runtime_error("llama load");Capture cap;auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=1;cp.n_threads_batch=1;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.cb_eval=cb;cp.cb_eval_user_data=&cap;auto* ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("context");engine::cpu::FalconH1Model native(argv[1],8,2ull<<30,!fp32);native.set_tensor_observer(capture,&cap);
 for(int t=0;t<4;++t){cap.native.clear();cap.ref.clear();auto start=std::chrono::steady_clock::now();auto id=std::int32_t(1+(t*17)%(native.vocab_size()-1));auto output=native.decode(id);auto mid=std::chrono::steady_clock::now();llama_token token=id;auto batch=llama_batch_get_one(&token,1);if(llama_decode(ctx,batch))throw std::runtime_error("llama decode");auto end=std::chrono::steady_clock::now();if(!cap.error.empty())throw std::runtime_error(cap.error);std::cout<<"token="<<t<<" native_ms="<<std::chrono::duration<double,std::milli>(mid-start).count()<<" ref_instrumented_ms="<<std::chrono::duration<double,std::milli>(end-mid).count()<<"\n";
  if(strict&&(cap.ref.count("attn_norm-0")==0||cap.ref.count("ssm_out-0")==0||cap.ref.count("Qcur-post-rope-1")==0||cap.ref.count("result_output")==0))throw std::runtime_error("missing expected reference stages");
  for(auto& [key,a]:cap.native){auto it=cap.ref.find(key);if(it==cap.ref.end())continue;double max=0,sq=0,ref_sq=0;for(size_t i=0;i<a.size();++i){double e=double(a[i])-it->second[i];max=std::max(max,std::abs(e));sq+=e*e;ref_sq+=double(it->second[i])*it->second[i];}if(strict&&max>1e-5)throw std::runtime_error("strict stage mismatch: "+key);std::cout<<"token="<<t<<" stage="<<key<<" n="<<a.size()<<" max_abs="<<max<<" rel_rms="<<std::sqrt(sq/std::max(ref_sq,1e-30))<<"\n";}
  auto* ref=llama_get_logits_ith(ctx,-1);if(!ref)throw std::runtime_error("missing logits");double max=0,sq=0,r=0;for(size_t i=0;i<output.size();++i){double e=double(output[i])-ref[i];max=std::max(max,std::abs(e));sq+=e*e;r+=double(ref[i])*ref[i];}if(strict&&max>1e-5)throw std::runtime_error("strict logits mismatch");std::cout<<"token="<<t<<" logits_max_abs="<<max<<" logits_rel_rms="<<std::sqrt(sq/r)<<" native_argmax="<<(std::max_element(output.begin(),output.end())-output.begin())<<" ref_argmax="<<(std::max_element(ref,ref+output.size())-ref)<<"\n";
 }
 llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

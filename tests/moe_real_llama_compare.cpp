// Optional same-file native CPU MoE vs pinned llama.cpp comparison.
// Diagnostics report mismatch; --strict-q8 gates a small synthetic fixture.
#include "engine/llama_model.h"
#include "engine/quant.h"
#include "engine/tensor.h"
#include "engine/gguf.h"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>
struct Capture{std::map<std::string,std::vector<float>> native,ref,native_weights,ref_weights;std::map<std::string,std::vector<std::size_t>> routes,ref_routes;std::string error;};
static void route(void* u,std::size_t layer,const std::size_t* ids,std::size_t n,std::size_t k){auto& c=*static_cast<Capture*>(u);c.routes["ffn_moe_topk-"+std::to_string(layer)]={ids,ids+n*k};}
static void capture(void* u,const char* name,std::size_t layer,const float* p,std::size_t n){auto& c=*static_cast<Capture*>(u);std::string key=name;if(layer!=std::size_t(-1))key+="-"+std::to_string(layer);c.native[key]={p,p+n};}
static void wroute(void* u,std::size_t layer,const float* w,std::size_t n,std::size_t k){auto& c=*static_cast<Capture*>(u);c.native_weights["ffn_moe_weights-"+std::to_string(layer)]={w,w+n*k};}
static bool cb(ggml_tensor* t,bool ask,void* u){auto& c=*static_cast<Capture*>(u);std::string key=t->name;
  // The native observer reports the weights actually used for output
  // accumulation (post-renormalization). llama.cpp names the raw softmax
  // weights "ffn_moe_weights" and the sum-normalized weights
  // "ffn_moe_weights_norm", so map the _norm variant onto the native key.
  bool weights_norm_variant=false;
  if(key.rfind("ffn_moe_weights_norm-",0)==0){weights_norm_variant=true;key="ffn_moe_weights-"+key.substr(21);}
  else if(key.rfind("ffn_moe_weights-",0)==0){return false;} // raw pre-normalization weights: native reports post-normalization only
  if(weights_norm_variant && c.native_weights.find(key)==c.native_weights.end())return false;
  auto it=c.native.find(key);auto ri=c.routes.find(key);auto iw=c.native_weights.find(key);if(it==c.native.end()&&ri==c.routes.end()&&iw==c.native_weights.end())return false;if(ask)return true;try{if(ri!=c.routes.end()){if(t->type!=GGML_TYPE_I32 || ggml_nelements(t)!=(int64_t)ri->second.size())throw std::runtime_error("route tensor mismatch "+key);std::vector<int32_t> ids(ri->second.size());ggml_backend_tensor_get(t,ids.data(),0,ids.size()*sizeof(int32_t));c.ref_routes[key].assign(ids.begin(),ids.end());return true;}
      if(iw!=c.native_weights.end()){const auto& a=iw->second;if(t->type!=GGML_TYPE_F32 || ggml_nelements(t)!=(int64_t)a.size())throw std::runtime_error("weight tensor mismatch "+key);std::vector<unsigned char> raw(ggml_nbytes(t));ggml_backend_tensor_get(t,raw.data(),0,raw.size());auto& v=c.ref_weights[key];v.resize(a.size());for(size_t i=0;i<a.size();++i){auto ix=i;size_t off=0;for(int j=0;j<4;++j){off+=(ix%t->ne[j])*t->nb[j];ix/=t->ne[j];}if(off+4>raw.size())throw std::runtime_error("stride "+key);std::memcpy(&v[i],raw.data()+off,4);}return true;}if(t->type!=GGML_TYPE_F32)throw std::runtime_error("non-F32 "+key);auto n=it->second.size();if(ggml_nelements(t)<(int64_t)n)throw std::runtime_error("size "+key);std::vector<unsigned char> raw(ggml_nbytes(t));ggml_backend_tensor_get(t,raw.data(),0,raw.size());auto& v=c.ref[key];v.resize(n);for(size_t i=0;i<n;++i){auto ix=i;size_t off=0;for(int j=0;j<4;++j){off+=(ix%t->ne[j])*t->nb[j];ix/=t->ne[j];}if(off+4>raw.size())throw std::runtime_error("stride "+key);std::memcpy(&v[i],raw.data()+off,4);}}catch(const std::exception& e){c.error=e.what();}return true;}
int main(int argc,char**argv){try{if(argc<2||argc>3)throw std::runtime_error("usage: moe_real_llama_compare MODEL [--ggml-q8|--strict-q8|--split-q8]");const bool strict_split=argc==3&&std::string(argv[2])=="--strict-split-q8";const bool diagnostic=argc==3&&(std::string(argv[2])=="--trace-q8" || std::string(argv[2])=="--trace-split-q8");const bool split=strict_split||(argc==3&&(std::string(argv[2])=="--split-q8" || std::string(argv[2])=="--trace-split-q8"));const bool strict=strict_split||(argc==3&&std::string(argv[2])=="--strict-q8");const bool q8=diagnostic||split||strict||(argc==3&&std::string(argv[2])=="--ggml-q8");if(argc==3&&!q8)throw std::runtime_error("invalid option");llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* model=llama_model_load_from_file(argv[1],mp);if(!model)throw std::runtime_error("llama load");Capture cap;auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=1;cp.n_threads_batch=1;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.cb_eval=cb;cp.cb_eval_user_data=&cap;auto* ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("context");engine::cpu::CpuExpertOffload offload{16ull<<20,false,strict_split?32u:1024u};auto native_owner=split?std::make_unique<engine::cpu::LlamaModel>(argv[1],8,2ull<<30,offload):std::make_unique<engine::cpu::LlamaModel>(argv[1],8,2ull<<30);auto& native=*native_owner;native.set_tensor_observer(capture,&cap);native.set_moe_route_observer(route,&cap);native.set_moe_route_weight_observer(wroute,&cap);if(q8)native.set_ggml_q8_activations(true);std::cout<<"activation="<<(q8?"partial-ggml-q8":"fp32")<<"\n";
 for(int t=0;t<4;++t){cap.native.clear();cap.ref.clear();cap.native_weights.clear();cap.ref_weights.clear();cap.routes.clear();cap.ref_routes.clear();auto start=std::chrono::steady_clock::now();auto id=std::int32_t(1+(t*17)%(native.vocab_size()-1));auto output=native.decode(id);auto mid=std::chrono::steady_clock::now();llama_token token=id;auto batch=llama_batch_get_one(&token,1);if(llama_decode(ctx,batch))throw std::runtime_error("llama decode");auto end=std::chrono::steady_clock::now();if(!cap.error.empty())throw std::runtime_error(cap.error);std::cout<<"token="<<t<<" native_ms="<<std::chrono::duration<double,std::milli>(mid-start).count()<<" ref_instrumented_ms="<<std::chrono::duration<double,std::milli>(end-mid).count()<<"\n";
  if(strict&&(cap.ref.count("attn_norm-0")==0||cap.ref.count("ffn_moe_out-0")==0||cap.ref.count("Qcur-1")==0||cap.ref.count("result_output")==0))throw std::runtime_error("missing expected reference stages");
  for(auto& [key,a]:cap.native){auto it=cap.ref.find(key);if(it==cap.ref.end())continue;double max=0,sq=0,ref_sq=0;for(size_t i=0;i<a.size();++i){if(!std::isfinite(a[i])||!std::isfinite(it->second[i]))throw std::runtime_error("nonfinite stage "+key);double e=double(a[i])-it->second[i];max=std::max(max,std::abs(e));sq+=e*e;ref_sq+=double(it->second[i])*it->second[i];}if(strict&&max>1e-5)throw std::runtime_error("strict stage mismatch: "+key);std::cout<<"token="<<t<<" stage="<<key<<" n="<<a.size()<<" max_abs="<<max<<" rel_rms="<<std::sqrt(sq/std::max(ref_sq,1e-30))<<"\n";}
  // Re-quantize both independently observed inputs and apply the very same
  // stored projection weights. This distinguishes threshold amplification from
  // a kernel mismatch; it does not feed reference values into either graph.
  if(diagnostic){engine::gguf::TensorFile file(argv[1]);for(std::size_t layer=0;layer<cap.routes.size();++layer){
   auto key=std::string("attn_norm-")+std::to_string(layer);auto a=cap.native.find(key),b=cap.ref.find(key);
   if(a==cap.native.end()||b==cap.ref.end()||a->second.size()!=b->second.size()||a->second.size()%256)continue;
   auto qa=engine::cpu::pack_ggml_q8_activations(a->second.data(),1,a->second.size(),true);
   auto qb=engine::cpu::pack_ggml_q8_activations(b->second.data(),1,b->second.size(),true);
   std::size_t changed=0,scale_changes=0;int largest=0;for(std::size_t z=0;z<qa.size();++z){scale_changes+=qa[z].scale!=qb[z].scale;for(int j=0;j<32;++j){int d=std::abs(int(qa[z].values[j])-int(qb[z].values[j]));changed+=d!=0;largest=std::max(largest,d);}}
   std::cout<<"token="<<t<<" threshold_layer="<<layer<<" changed_codes="<<changed<<" max_code_delta="<<largest<<" scale_blocks_changed="<<scale_changes;
   for(const char* q:{"q","k","v"}){auto name=std::string("blk.")+std::to_string(layer)+".attn_"+q+".weight";engine::cpu::Matrix m(file.read(name,64ull<<20));
    if((m.type()!=12&&m.type()!=14)||m.cols()!=a->second.size()){std::cout<<" "<<q<<"_skip=1";continue;}
    std::vector<float> x(m.rows()),y(m.rows());m.multiply_q8(qa.data(),x.data(),1);m.multiply_q8(qb.data(),y.data(),1);double delta=0;for(std::size_t j=0;j<x.size();++j)delta=std::max(delta,std::abs(double(x[j])-y[j]));std::cout<<" "<<q<<"_replay_input_effect="<<delta;
   }std::cout<<"\n";
  }}
  std::size_t route_match=0,route_order=0;for(const auto& [key,ids]:cap.routes){auto it=cap.ref_routes.find(key);if(it==cap.ref_routes.end())continue;route_order+=ids!=it->second;auto a=ids,b=it->second;std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());route_match+=a!=b;}
  if(strict && (cap.routes.empty()||cap.routes.size()!=cap.ref_routes.size()||route_match))throw std::runtime_error("strict route mismatch");
  std::cout<<"token="<<t<<" native_route_layers="<<cap.routes.size()<<" ref_route_layers="<<cap.ref_routes.size()<<" set_mismatches="<<route_match<<" order_mismatches="<<route_order<<"\n";
  // Weight comparison follows route-set/order fidelity: these are the same
  // per-slot weights used for output accumulation.
  std::size_t weight_missing=0,weight_mismatch=0;
  for(const auto& [key,w]:cap.native_weights){
    auto it=cap.ref_weights.find(key);
    if(it==cap.ref_weights.end()||it->second.size()!=w.size()){++weight_missing;continue;}
    double max=0,sq=0,r=0;for(size_t i=0;i<w.size();++i){auto d=std::abs(double(w[i])-double(it->second[i]));max=std::max(max,d);sq+=d*d;r+=double(it->second[i])*it->second[i];}
    double rel=std::sqrt(sq/std::max(r,1e-30));
    std::cout<<"token="<<t<<" route_weight="<<key<<" n="<<w.size()<<" max_abs="<<max<<" rel_rms="<<rel<<"\n";
    if(std::getenv("MOE_COMPARE_VERBOSE")) for(size_t i=0;i<w.size();++i) std::cout<<"token="<<t<<" route_weight_slot="<<key<<" i="<<i<<" native="<<w[i]<<" ref="<<it->second[i]<<"\n";
    if(max>1e-6)weight_mismatch++;
  }
  std::cout<<"token="<<t<<" route_weight_layers="<<cap.native_weights.size()<<" ref_weight_layers="<<cap.ref_weights.size()<<" missing="<<weight_missing<<" over_1e-6="<<weight_mismatch<<"\n";
  auto* ref=llama_get_logits_ith(ctx,-1);if(!ref)throw std::runtime_error("missing logits");double max=0,sq=0,r=0;for(size_t i=0;i<output.size();++i){if(!std::isfinite(output[i])||!std::isfinite(ref[i]))throw std::runtime_error("nonfinite logits");double e=double(output[i])-ref[i];max=std::max(max,std::abs(e));sq+=e*e;r+=double(ref[i])*ref[i];}if(strict&&max>1e-5)throw std::runtime_error("strict logits mismatch");std::cout<<"token="<<t<<" logits_max_abs="<<max<<" logits_rel_rms="<<std::sqrt(sq/r)<<" native_argmax="<<(std::max_element(output.begin(),output.end())-output.begin())<<" ref_argmax="<<(std::max_element(ref,ref+output.size())-ref)<<"\n";
 }
 llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

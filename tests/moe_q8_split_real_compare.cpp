// Diagnostic: same-file resident unsplit vs file-backed split Q8 execution.
// Difference reports are not a proof of reference parity or a timing benchmark.
#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
struct Capture {std::map<std::string,std::vector<float>> stages;std::map<std::size_t,std::vector<std::size_t>> routes;};
static void stage(void* u,const char* name,std::size_t layer,const float* x,std::size_t n){auto& c=*static_cast<Capture*>(u);c.stages[std::string(name)+"-"+std::to_string(layer)]={x,x+n};}
static void route(void* u,std::size_t layer,const std::size_t* ids,std::size_t n,std::size_t k){static_cast<Capture*>(u)->routes[layer]={ids,ids+n*k};}
int main(int argc,char**argv){try{if(argc!=3)throw std::runtime_error("usage: moe_q8_split_real_compare MODEL SPLIT");auto split_size=std::stoull(argv[2]);engine::cpu::LlamaModel a(argv[1],8,2ull<<30),b(argv[1],8,2ull<<30,engine::cpu::CpuExpertOffload{16ull<<20,false,split_size});a.set_ggml_q8_activations(true);b.set_ggml_q8_activations(true);Capture ca,cb;a.set_tensor_observer(stage,&ca);b.set_tensor_observer(stage,&cb);a.set_moe_route_observer(route,&ca);b.set_moe_route_observer(route,&cb);
for(int t=0;t<4;++t){ca.stages.clear();cb.stages.clear();ca.routes.clear();cb.routes.clear();auto token=1+(t*17)%(a.vocab_size()-1);auto x=a.decode(token),y=b.decode(token);double max=0;for(std::size_t i=0;i<x.size();++i){if(!std::isfinite(x[i])||!std::isfinite(y[i]))throw std::runtime_error("nonfinite logits");max=std::max(max,std::abs(double(x[i])-y[i]));}std::size_t route_diffs=0;for(const auto& [key,v]:ca.routes){auto it=cb.routes.find(key);if(it==cb.routes.end()||v!=it->second)++route_diffs;}std::cout<<"token="<<t<<" logits_max_abs="<<max<<" route_order_mismatches="<<route_diffs<<"\n";
for(const auto& [name,v]:ca.stages){auto it=cb.stages.find(name);if(it==cb.stages.end()||it->second.size()!=v.size())continue;double e=0;for(std::size_t j=0;j<v.size();++j){if(!std::isfinite(v[j])||!std::isfinite(it->second[j]))throw std::runtime_error("nonfinite stage");e=std::max(e,std::abs(double(v[j])-it->second[j]));}std::cout<<"token="<<t<<" stage="<<name<<" max_abs="<<e<<"\n";}}
return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

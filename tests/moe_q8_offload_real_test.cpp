// Optional same-file verification of resident versus file-backed GGML-Q8 experts.
#include "engine/llama_model.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){try{if(argc!=2)throw std::invalid_argument("usage: moe_q8_offload_real_test model.gguf");for(std::size_t budget:{std::size_t(0),std::size_t(16ull<<20)}){engine::cpu::LlamaModel a(argv[1],8,512ull<<20),b(argv[1],8,512ull<<20,engine::cpu::CpuExpertOffload{budget,false});a.set_ggml_q8_activations(true);b.set_ggml_q8_activations(true);a.set_threads(2);b.set_threads(2);double err=0;for(int id:{1,18}){auto x=a.decode(id),y=b.decode(id);for(std::size_t i=0;i<x.size();++i){if(!std::isfinite(x[i])||!std::isfinite(y[i]))throw std::runtime_error("nonfinite output");err=std::max(err,std::abs(double(x[i])-y[i]));}}auto stats=b.expert_cache_stats();std::cout<<"budget="<<budget<<" max_abs="<<err<<" file_reads="<<stats.file_reads<<"\n";if(err>1e-6||!stats.file_reads)throw std::runtime_error("cache mismatch");}return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

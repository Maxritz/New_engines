// Workload-only timing; run modes in alternating process order on one model.
#include "engine/llama_model.h"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc,char**argv){try{if(argc!=3)throw std::runtime_error("usage: moe_split_q8_bench MODEL split-q8|split-fp32");const std::string mode=argv[2];if(mode!="split-q8"&&mode!="split-fp32")throw std::invalid_argument("mode");engine::cpu::LlamaModel model(argv[1],8,2ull<<30,engine::cpu::CpuExpertOffload{16ull<<20,false,1024});model.set_threads(1);if(mode=="split-q8")model.set_ggml_q8_activations(true);for(int round=0;round<3;++round){model.reset();double checksum=0;auto start=std::chrono::steady_clock::now();for(int token:{1,18,35,52}){auto y=model.decode(token);for(std::size_t j=0;j<y.size();j+=1009)checksum+=y[j];}auto end=std::chrono::steady_clock::now();std::cout<<"mode="<<mode<<" round="<<round<<" ms="<<std::chrono::duration<double,std::milli>(end-start).count()<<" checksum="<<checksum<<" reads="<<model.expert_cache_stats().file_reads<<" hits="<<model.expert_cache_stats().hits<<" evictions="<<model.expert_cache_stats().evictions<<" resident="<<model.expert_cache_stats().resident_bytes<<"\n";}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

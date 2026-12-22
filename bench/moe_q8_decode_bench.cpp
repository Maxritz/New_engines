// One-process decode timings; run separate builds in alternating process order.
#include "engine/llama_model.h"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){try{if(argc!=2)throw std::invalid_argument("usage: moe_q8_decode_bench MODEL");engine::cpu::LlamaModel model(argv[1],16,512ull<<20);model.set_ggml_q8_activations(true);model.set_threads(1);const std::vector<int> ids{1,18,35,52};for(int round=0;round<4;++round){model.reset();auto start=std::chrono::steady_clock::now();double checksum=0;for(auto id:ids){auto output=model.decode(id);for(std::size_t j=0;j<output.size();j+=1009)checksum+=output[j];}auto end=std::chrono::steady_clock::now();std::cout<<"round="<<round<<" tokens="<<ids.size()<<" ms="<<std::chrono::duration<double,std::milli>(end-start).count()<<" checksum="<<checksum<<'\n';}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

// Forced single-stream decode, including every output logit for parity checks.
#include "engine/llama_model.h"
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
int main(int argc,char** argv){
 try{
    if(argc!=3){std::cerr<<"usage: moe_single_decode_bench MODEL OUTPUT_LOGITS\n";return 2;}
    LlamaModel model(argv[1],128,512ull<<20);model.set_threads(2);
    for(int round=0;round<7;++round){
        model.reset();std::vector<std::vector<float>> logits;logits.reserve(16);
        const auto start=std::chrono::steady_clock::now();
        for(int t=0;t<16;++t)logits.push_back(model.decode(1+(t*131+23)%(model.vocab_size()-1)));
        const auto stop=std::chrono::steady_clock::now();
        if(round==0){std::ofstream file(argv[2],std::ios::binary);if(!file)throw std::runtime_error("cannot open logit output");
            for(const auto& row:logits)file.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(float));
            if(!file)throw std::runtime_error("cannot write logit output");
        } else std::cout<<"round="<<round<<" decode_ms="<<std::chrono::duration<double,std::milli>(stop-start).count()<<'\n';
    }
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

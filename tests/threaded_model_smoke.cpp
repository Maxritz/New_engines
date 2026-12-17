// Optional model-backed stress/sanitizer test for persistent workers.
#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){
    if(argc!=2){std::cerr<<"usage: threaded_model_smoke MODEL.gguf\n";return 2;}
    try {
        engine::cpu::LlamaModel a(argv[1],64,512ull*1024*1024),b(argv[1],64,512ull*1024*1024);b.set_threads(2);b.set_fused_ffn(true);b.set_fused_qkv(true);b.set_decode_ffn_parallel(true);b.set_decode_ffn_tile_activation(true);if(!b.set_packed_q8_head(true))throw std::runtime_error("packed head unsupported");
        std::vector<std::int32_t> ids(32);for(std::size_t i=0;i<ids.size();++i)ids[i]=1+((i*97+17)%(a.vocab_size()-1));
        auto compare=[](const auto& x,const auto& y){double e=0;for(std::size_t i=0;i<x.size();++i)e=std::max(e,double(std::abs(x[i]-y[i])));if(e>1e-4)throw std::runtime_error("threaded mismatch");};
        for(int r=0;r<3;++r){a.reset();b.reset();compare(a.prefill(ids),b.prefill(ids));for(int j=0;j<3;++j)compare(a.decode(42+j),b.decode(42+j));}
        b.set_threads(1);b.set_threads(2);std::cout<<"threaded model stress passed\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

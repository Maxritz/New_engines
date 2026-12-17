#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
int main(int argc,char**argv){
    if(argc<2 || argc>3){std::cerr<<"usage: ffn_fusion_bench MODEL.gguf [THREADS]\n";return 2;}
    try{
        const int threads=argc==3?std::stoi(argv[2]):1;if(threads<1||threads>64)throw std::invalid_argument("invalid threads");
        engine::cpu::LlamaModel m(argv[1],64,512ull*1024*1024);m.set_threads(threads);
        std::vector<std::int32_t> tokens(32);for(std::size_t i=0;i<tokens.size();++i)tokens[i]=1+((i*97+17)%(m.vocab_size()-1));
        auto run=[&](int fused){m.reset();m.set_fused_ffn(fused);return m.prefill(tokens);};
        auto ref=run(0),other=run(1);double err=0;for(std::size_t i=0;i<ref.size();++i)err=std::max(err,double(std::abs(ref[i]-other[i])));
        if(err>1e-4)throw std::runtime_error("fusion mismatch");
        for(int i=0;i<2;++i){run(0);run(1);}std::vector<double> times[2];double checksum[2]={};
        for(int r=0;r<9;++r)for(int j=0;j<2;++j){int which=(r+j)%2;m.reset();m.set_fused_ffn(which);auto a=std::chrono::steady_clock::now();auto out=m.prefill(tokens);auto b=std::chrono::steady_clock::now();times[which].push_back(std::chrono::duration<double,std::milli>(b-a).count());checksum[which]+=out[r];}
        for(int which=0;which<2;++which){auto sorted=times[which];std::sort(sorted.begin(),sorted.end());std::cout<<"threads="<<threads<<" fused="<<which<<" median_ms="<<sorted[4]<<" samples_ms=";for(auto v:times[which])std::cout<<v<<',';std::cout<<" max_abs="<<err<<" checksum="<<checksum[which]<<'\n';}
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

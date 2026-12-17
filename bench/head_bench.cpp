#include "engine/gguf.h"
#include "engine/tensor.h"
#include "engine/cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
int main(int argc,char**argv) {
    if(argc<2 || argc>3 || (argc==3 && std::string(argv[2])!="--compare-f32")){std::cerr<<"usage: head_bench MODEL.gguf [--compare-f32]\n";return 1;}
    auto meta=engine::gguf::inspect(argv[1]); bool found=false; std::string name="token_embd.weight";
    for(const auto& t:meta.tensors)if(t.name=="output.weight"){found=true;break;}
    if(found)name="output.weight";
    engine::cpu::Matrix matrix(engine::gguf::read_tensor(argv[1],name,1ull<<32));
    std::vector<float> x(matrix.cols()),y(matrix.rows()),ref(matrix.rows()),packed;
    for(std::size_t i=0;i<x.size();++i)x[i]=std::sin(float(i)*0.13f);
    const bool compare=argc==3;
    if(compare){packed.resize(matrix.rows()*matrix.cols());for(std::size_t r=0;r<matrix.rows();++r)matrix.row(r,packed.data()+r*matrix.cols());}
    const auto f32=engine::cpu::gemv();
    auto run=[&](int mode){if(mode) f32(packed.data(),x.data(),y.data(),matrix.rows(),matrix.cols());else matrix.multiply(x.data(),y.data());};
    run(0);ref=y;double max_error=0;
    if(compare){run(1);for(std::size_t i=0;i<y.size();++i)max_error=std::max(max_error,double(std::abs(y[i]-ref[i])));}
    for(int i=0;i<4;++i){run(0);if(compare)run(1);}
    std::vector<double> samples[2];double checksum[2]={};
    for(int r=0;r<11;++r)for(int j=0;j<(compare?2:1);++j){int mode=compare?(r+j)%2:0;auto start=std::chrono::steady_clock::now();
        for(int i=0;i<8;++i)run(mode);
        auto end=std::chrono::steady_clock::now();samples[mode].push_back(std::chrono::duration<double,std::milli>(end-start).count()/8);checksum[mode]+=y[(r*97)%y.size()];}
    for(int mode=0;mode<(compare?2:1);++mode){auto sorted=samples[mode];std::sort(sorted.begin(),sorted.end());
        std::cout<<"tensor="<<name<<" mode="<<(mode?"expanded-f32":"quantized")<<" rows="<<matrix.rows()<<" cols="<<matrix.cols()<<" weight_bytes="<<(mode?packed.size()*sizeof(float):matrix.byte_size())<<" median_ms="<<sorted[5]<<" samples_ms=";
        for(auto t:samples[mode])std::cout<<t<<',';std::cout<<" max_abs="<<max_error<<" checksum="<<checksum[mode]<<'\n';}
}

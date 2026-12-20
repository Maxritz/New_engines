// Diagnostic single-thread projection timings, not an end-to-end benchmark.
// Real GGUF expert weights, deterministic synthetic FP32 inputs.
#include "engine/gguf.h"
#include "engine/tensor.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) {
    if(argc!=2){std::cerr<<"usage: expert_projection_profile MODEL.gguf\n";return 2;}
    try {
        for(const auto* name:{"blk.0.ffn_gate_exps.weight","blk.0.ffn_up_exps.weight","blk.0.ffn_down_exps.weight"}) {
            auto data=engine::gguf::read_tensor(argv[1],name,256ull<<20);
            if(data.descriptor.dimensions.size()!=3)throw std::runtime_error("expected three-dimensional expert weights");
            const auto cols=std::size_t(data.descriptor.dimensions[0]),rows=std::size_t(data.descriptor.dimensions[1]),experts=std::size_t(data.descriptor.dimensions[2]);
            if(!cols || !rows || !experts || rows>SIZE_MAX/experts || rows>SIZE_MAX/4 || cols>SIZE_MAX/4)throw std::runtime_error("invalid expert shape");
            data.descriptor.dimensions={cols,rows*experts};
            engine::cpu::Matrix matrix(std::move(data));
            std::vector<float> input(4*cols),output(4*rows);
            for(std::size_t i=0;i<input.size();++i)input[i]=float(int((i*37+19)%1001)-500)/503.f;
            for(std::size_t count=1;count<=4;++count)for(int rotate=0;rotate<2;++rotate) {
                double checksum=0;
                constexpr int rounds=7,iterations=160;
                for(int round=0;round<rounds;++round) {
                    auto start=Clock::now();
                    for(int i=0;i<iterations;++i){const auto e=rotate?std::size_t(i)%experts:0;matrix.multiply_batch_rows(input.data(),output.data(),count,e*rows,rows);checksum+=output[std::size_t(i)%(count*rows)];}
                    auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/iterations;
                    if(round)std::cout<<"matrix="<<name<<" type="<<matrix.type()<<" count="<<count<<" mode="<<(rotate?"rotate":"hot")<<" round="<<round<<" us_per_call="<<elapsed<<'\n';
                }
                if(!std::isfinite(checksum))throw std::runtime_error("non-finite projection checksum");
                std::cout<<"matrix="<<name<<" count="<<count<<" mode="<<(rotate?"rotate":"hot")<<" checksum="<<checksum<<'\n';
            }
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

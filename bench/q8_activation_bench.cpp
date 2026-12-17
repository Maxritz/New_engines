#include "engine/gguf.h"
#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){
    if(argc!=2){std::cerr<<"usage: q8_activation_bench MODEL.gguf\n";return 2;}
    try {for(const auto* name:{"blk.0.ffn_gate.weight","blk.0.ffn_down.weight","blk.0.attn_v.weight","blk.0.attn_output.weight"}){
        auto w=engine::gguf::read_tensor(argv[1],name,512ull*1024*1024);const auto type=w.descriptor.type;
        if(type!=12 && type!=20 && type!=6 && type!=7){std::cout<<"skip "<<name<<" type="<<type<<'\n';continue;}
        const std::size_t cols=w.descriptor.dimensions[0],rows=w.descriptor.dimensions[1],n=32;
        std::vector<float>x(n*cols),y(n*rows),ref(n*rows);for(std::size_t i=0;i<x.size();++i)x[i]=std::sin(float(i)*.013f);
        auto packed=engine::cpu::pack_q8_activations(x.data(),n,cols);
        auto fp=[&]{for(std::size_t i=0;i<n;i+=8){auto fn=type==20?engine::cpu::gemm8_iq4_nl:type==12?engine::cpu::gemm8_q4_k:type==6?engine::cpu::gemm8_q5_0:engine::cpu::gemm8_q5_1;if(!fn(w.bytes.data(),x.data()+i*cols,y.data()+i*rows,rows,cols))throw std::runtime_error("FP GEMM failed");}};
        auto q8=[&]{if(!engine::cpu::gemm_q8_activations(type,w.bytes.data(),packed.data(),y.data(),rows,cols,n))throw std::runtime_error("Q8 GEMM failed");};
        fp();ref=y;q8();double max=0,mean=0;for(std::size_t i=0;i<y.size();++i){const double e=std::abs(y[i]-ref[i]);max=std::max(max,e);mean+=e;}mean/=y.size();
        std::vector<double> samples[3];double checksum[3]={};
        for(int i=0;i<2;++i){fp();q8();}
        for(int r=0;r<9;++r)for(int j=0;j<3;++j){int mode=(r+j)%3;auto a=std::chrono::steady_clock::now();
            for(int k=0;k<3;++k){if(mode==0)fp();else if(mode==1)q8();else packed=engine::cpu::pack_q8_activations(x.data(),n,cols);}
            auto b=std::chrono::steady_clock::now();samples[mode].push_back(std::chrono::duration<double,std::milli>(b-a).count()/3);checksum[mode]+=mode==2?packed[0].scale:y[r];}
        for(int mode=0;mode<3;++mode){auto v=samples[mode];std::sort(v.begin(),v.end());std::cout<<"tensor="<<name<<" mode="<<(mode==0?"fp32-activation":mode==1?"q8-prepacked":"pack-only")<<" median_ms="<<v[4]<<" samples_ms=";for(auto a:samples[mode])std::cout<<a<<',';std::cout<<" max_abs="<<max<<" mean_abs="<<mean<<" checksum="<<checksum[mode]<<'\n';}
    }}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}

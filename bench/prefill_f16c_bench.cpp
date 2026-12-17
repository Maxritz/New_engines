#include "engine/gguf.h"
#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using Kernel=bool(*)(const std::uint8_t*,const float*,float*,std::size_t,std::size_t);
int main(int argc,char**argv) {
    if(argc!=2){std::cerr<<"usage: prefill_gemm_bench MODEL.gguf\n";return 2;}
    try {
        for(const auto* name:{"blk.0.ffn_gate.weight","blk.0.ffn_down.weight","blk.0.attn_v.weight","blk.0.attn_output.weight"}) {
            auto t=engine::gguf::read_tensor(argv[1],name,512ull*1024*1024);auto type=t.descriptor.type;
            auto cols=std::size_t(t.descriptor.dimensions[0]),rows=std::size_t(t.descriptor.dimensions[1]);
            Kernel pair=type==20?engine::cpu::gemv2_iq4_nl:type==12?engine::cpu::gemv2_q4_k:type==6?engine::cpu::gemv2_q5_0:type==7?engine::cpu::gemv2_q5_1:nullptr;
            Kernel four=type==20?engine::cpu::gemm4_iq4_nl:type==12?engine::cpu::gemm4_q4_k:type==6?engine::cpu::gemm4_q5_0:type==7?engine::cpu::gemm4_q5_1:nullptr;
            Kernel eight=type==20?engine::cpu::gemm8_iq4_nl:type==12?engine::cpu::gemm8_q4_k:type==6?engine::cpu::gemm8_q5_0:type==7?engine::cpu::gemm8_q5_1:nullptr;
            if(!pair||!four||!eight){std::cout<<"skip unsupported type="<<type<<" tensor="<<name<<'\n';continue;}
            constexpr std::size_t n=32;std::vector<float> x(n*cols),y(n*rows),ref(n*rows);
            for(std::size_t i=0;i<x.size();++i)x[i]=std::sin(float(i)*.013f);
            auto run=[&](int mode){for(std::size_t i=0;i<n;i+=8)if(!(mode ? engine::cpu::gemm8_fp32_f16c(type,t.bytes.data(),x.data()+i*cols,y.data()+i*rows,rows,cols) : eight(t.bytes.data(),x.data()+i*cols,y.data()+i*rows,rows,cols)))throw std::runtime_error("kernel failed");};
            run(0);ref=y;double err=0;for(int m=1;m<2;++m){run(m);for(std::size_t i=0;i<y.size();++i)err=std::max(err,double(std::abs(y[i]-ref[i])));}
            if(err>0.002)throw std::runtime_error("GEMM mismatch");
            for(int i=0;i<2;++i){run(0);run(1);}std::vector<double> samples[3];double sum[3]={};
            for(int r=0;r<9;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto a=std::chrono::steady_clock::now();for(int it=0;it<4;++it)run(mode);auto b=std::chrono::steady_clock::now();samples[mode].push_back(std::chrono::duration<double,std::milli>(b-a).count()/4);sum[mode]+=y[(r*23)%y.size()];}
            for(int mode=0;mode<2;++mode){auto sorted=samples[mode];std::sort(sorted.begin(),sorted.end());std::cout<<"tensor="<<name<<" type="<<type<<" mode="<<(mode?"f16c":"baseline")<<" rows="<<rows<<" cols="<<cols<<" tokens="<<n<<" median_ms="<<sorted[4]<<" samples_ms=";for(double v:samples[mode])std::cout<<v<<',';std::cout<<" max_abs="<<err<<" checksum="<<sum[mode]<<'\n';}
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

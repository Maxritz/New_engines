#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using Kernel=bool (*)(const std::uint8_t*,const float*,float*,std::size_t,std::size_t);
int main() {
    constexpr std::size_t rows=4096, cols=4096, rounds=7, iterations=5;
    std::mt19937 rng(42); std::vector<float> x(cols), y(rows);
    for(auto& v:x) v=float(int(rng()%101)-50)/50;
    for(int format:{0,1,2,3}) {
        const std::size_t stride=format==1?34:format==3?144:18;
        const std::size_t block=format==3?256:32;
        std::vector<std::uint8_t> a(rows*(cols/block)*stride);
        for(std::size_t b=0;b<rows*(cols/block);++b) {
            auto* p=a.data()+b*stride; p[0]=0; p[1]=0x38;
            for(std::size_t j=2;j<stride;++j) p[j]=std::uint8_t(rng());
            if(format==3) { p[2]=0; p[3]=0x38; }
        }
        Kernel scalar=format==0?engine::cpu::gemv_q4_0_scalar:format==1?engine::cpu::gemv_q8_0_scalar:format==2?engine::cpu::gemv_iq4_nl_scalar:engine::cpu::gemv_q4_k_scalar;
        Kernel optimized=format==0?engine::cpu::gemv_q4_0:format==1?engine::cpu::gemv_q8_0:format==2?engine::cpu::gemv_iq4_nl:engine::cpu::gemv_q4_k;
        std::vector<double> times[2]; double checksum[2]={};
        for(int i=0;i<2;++i) { scalar(a.data(),x.data(),y.data(),rows,cols); optimized(a.data(),x.data(),y.data(),rows,cols); }
        for(std::size_t run=0;run<rounds;++run) for(int j=0;j<2;++j) {
            int which=(int(run)+j)%2; Kernel fn=which?optimized:scalar;
            const auto start=std::chrono::steady_clock::now();
            for(std::size_t n=0;n<iterations;++n) fn(a.data(),x.data(),y.data(),rows,cols);
            const auto end=std::chrono::steady_clock::now();
            times[which].push_back(std::chrono::duration<double,std::milli>(end-start).count()/iterations);
            checksum[which]+=y[run];
        }
        for(int which=0;which<2;++which) {
            auto sorted=times[which]; std::sort(sorted.begin(),sorted.end());
            std::cout << "format="<<(format==0?"Q4_0":format==1?"Q8_0":format==2?"IQ4_NL":"Q4_K")<<" kernel="<<(which?engine::cpu::quant_backend_name():"scalar")
                <<" threads=1 rows="<<rows<<" cols="<<cols<<" rounds="<<rounds<<" iterations="<<iterations
                <<" median_ms="<<std::fixed<<std::setprecision(4)<<sorted[rounds/2]<<" samples_ms=";
            for(auto t:times[which]) std::cout << t << ',';
            std::cout << " checksum="<<checksum[which]<<'\n';
        }
    }
}

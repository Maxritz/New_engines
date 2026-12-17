#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
int main(){constexpr size_t rows=1024,cols=1024;std::mt19937 rng(42);std::vector<float>x(cols),y(rows),ref;for(auto&v:x)v=float(int(rng()%201)-100)/100;
 for(int type:{13,14}){size_t bytes=type==13?176:210;std::vector<uint8_t>w(rows*(cols/256)*bytes);for(size_t i=0;i<rows*(cols/256);++i){auto*p=w.data()+i*bytes;for(size_t j=0;j<bytes;++j)p[j]=rng();int off=type==13?0:208;p[off]=0;p[off+1]=0x2c;if(type==13){p[2]=0;p[3]=0x2c;}}
 auto run=[&](int m){auto fn=type==13?(m?engine::cpu::gemv_q5_k:engine::cpu::gemv_q5_k_scalar):(m?engine::cpu::gemv_q6_k:engine::cpu::gemv_q6_k_scalar);if(!fn(w.data(),x.data(),y.data(),rows,cols))throw 1;};run(0);ref=y;run(1);double err=0;for(size_t i=0;i<rows;++i)err=std::max(err,std::abs(double(y[i])-ref[i]));for(int i=0;i<2;++i){run(0);run(1);}std::vector<double> t[2];double checks[2]={};for(int r=0;r<11;++r)for(int j=0;j<2;++j){int m=(r+j)%2;auto a=std::chrono::steady_clock::now();for(int k=0;k<3;++k)run(m);auto b=std::chrono::steady_clock::now();t[m].push_back(std::chrono::duration<double,std::milli>(b-a).count()/3);checks[m]+=y[r*7];}for(int m=0;m<2;++m){auto sorted=t[m];std::sort(sorted.begin(),sorted.end());std::cout<<"type="<<type<<" mode="<<(m?"avx2":"scalar")<<" rows="<<rows<<" cols="<<cols<<" median_ms="<<sorted[5]<<" samples=";for(auto v:t[m])std::cout<<v<<',';std::cout<<" max_abs="<<err<<" checksum="<<checks[m]<<'\n';}}
}

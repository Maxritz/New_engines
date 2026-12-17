#include "engine/gguf.h"
#include "engine/tensor.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
int main(int argc,char**argv){
 if(argc!=2){std::cerr<<"usage: q8_head_bench MODEL.gguf\n";return 2;}
 engine::cpu::Matrix m(engine::gguf::read_tensor(argv[1],"token_embd.weight",512ull<<20));engine::cpu::ThreadPool pool(2);
 std::vector<float>x(m.cols()),y(m.rows()),ref;for(size_t i=0;i<x.size();++i)x[i]=std::sin(i*.13f);auto p=engine::cpu::pack_q8_activations(x.data(),1,x.size());
 auto run=[&](int mode){if(mode==0)m.multiply(x.data(),y.data());if(mode==1)m.multiply_q8(p.data(),y.data(),1);if(mode==2)pool.run(m.rows(),[&](size_t a,size_t b){m.multiply_rows(x.data(),y.data()+a,a,b-a);});if(mode==3)pool.run(m.rows(),[&](size_t a,size_t b){m.multiply_q8_rows(p.data(),y.data()+a,1,a,b-a);});};
 run(0);ref=y;run(1);double err=0;for(size_t i=0;i<y.size();++i)err=std::max(err,double(std::abs(y[i]-ref[i])));
 for(int i=0;i<4;++i)run(i);std::vector<double> samples[4];double checksum[4]={};
 for(int r=0;r<11;++r)for(int j=0;j<4;++j){int mode=(r+j)%4;auto a=std::chrono::steady_clock::now();for(int k=0;k<4;++k)run(mode);auto b=std::chrono::steady_clock::now();samples[mode].push_back(std::chrono::duration<double,std::milli>(b-a).count()/4);checksum[mode]+=y[r*97];}
 for(int i=0;i<4;++i){auto sorted=samples[i];std::sort(sorted.begin(),sorted.end());std::cout<<"mode="<<(i%2?"q8":"fp32")<<" threads="<<(i/2+1)<<" median_ms="<<sorted[5]<<" samples=";for(auto t:samples[i])std::cout<<t<<',';std::cout<<" max_abs="<<err<<" checksum="<<checksum[i]<<'\n';}
}

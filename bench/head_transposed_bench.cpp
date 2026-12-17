#include "engine/gguf.h"
#include "engine/quant.h"
#include "engine/thread_pool.h"
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
struct Block {float scale[8];int8_t weights[32][8];};
__attribute__((target("avx2,fma"))) static void run8(const Block* data,const float*x,float*y,size_t rows,size_t cols){
 size_t blocks=cols/32;for(size_t r=0;r<rows;r+=8){auto sum=_mm256_setzero_ps();for(size_t b=0;b<blocks;++b){auto& p=data[(r/8)*blocks+b];auto dot=_mm256_setzero_ps();for(int k=0;k<32;++k){auto raw=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p.weights[k]));auto vals=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));dot=_mm256_fmadd_ps(vals,_mm256_set1_ps(x[b*32+k]),dot);}sum=_mm256_fmadd_ps(dot,_mm256_loadu_ps(p.scale),sum);}alignas(32)float tmp[8];_mm256_store_ps(tmp,sum);for(size_t t=0;t<std::min<size_t>(8,rows-r);++t)y[r+t]=tmp[t];}}
int main(int argc,char**argv){if(argc!=2)return 2;__builtin_cpu_init();if(!__builtin_cpu_supports("avx2")||!__builtin_cpu_supports("fma"))return 2;auto w=engine::gguf::read_tensor(argv[1],"token_embd.weight",512ull<<20);if(w.descriptor.type!=8)return 2;size_t cols=w.descriptor.dimensions[0],rows=w.descriptor.dimensions[1],blocks=cols/32;std::vector<Block> data(((rows+7)/8)*blocks);for(size_t r=0;r<rows;++r)for(size_t b=0;b<blocks;++b){auto p=w.bytes.data()+(r*blocks+b)*34;auto& dst=data[(r/8)*blocks+b];dst.scale[r%8]=engine::cpu::fp16_to_fp32(p);for(int k=0;k<32;++k)std::memcpy(&dst.weights[k][r%8],p+2+k,1);}
 engine::cpu::ThreadPool pool(2);std::vector<float>x(cols),y(rows),ref;for(size_t i=0;i<cols;++i)x[i]=std::sin(i*.13f);
 auto run=[&](int m){if(m==0)engine::cpu::gemv_q8_0(w.bytes.data(),x.data(),y.data(),rows,cols);else if(m==1)run8(data.data(),x.data(),y.data(),rows,cols);else pool.run((rows+7)/8,[&](size_t a,size_t b){const auto start=a*8,end=std::min(rows,b*8);if(m==2)engine::cpu::gemv_q8_0(w.bytes.data()+start*blocks*34,x.data(),y.data()+start,end-start,cols);else run8(data.data()+a*blocks,x.data(),y.data()+start,end-start,cols);});};
 run(0);ref=y;run(1);double err=0;for(size_t i=0;i<rows;++i)err=std::max(err,std::abs(double(y[i])-ref[i]));for(int i=0;i<2;++i)for(int m=0;m<4;++m)run(m);
 std::vector<double>s[4];double checks[4]={};for(int r=0;r<13;++r)for(int j=0;j<4;++j){int m=(r+j)%4;auto a=std::chrono::steady_clock::now();for(int k=0;k<4;++k)run(m);auto b=std::chrono::steady_clock::now();s[m].push_back(std::chrono::duration<double,std::milli>(b-a).count()/4);checks[m]+=y[r*97];}
 for(int m=0;m<4;++m){auto a=s[m];std::sort(a.begin(),a.end());std::cout<<"mode="<<(m%2?"transpose8":"original")<<" threads="<<(m/2+1)<<" median_ms="<<a[6]<<" samples=";for(auto t:s[m])std::cout<<t<<',';std::cout<<" max_abs="<<err<<" bytes="<<(m%2?data.size()*sizeof(Block):w.bytes.size())<<" checksum="<<checks[m]<<'\n';}}

#include "engine/gguf.h"
#include "engine/tensor.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){if(argc!=2)return 2;auto data=engine::gguf::read_tensor(argv[1],"blk.0.attn_output.weight",512ull<<20);Matrix m(data),packed(std::move(data));auto start=Clock::now();if(!packed.prepare_q8_integer_rows8())return 2;double pack_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();for(int count:{1,4,8,32}){
 std::vector<float>x(m.cols()*count),a(m.rows()*count),b(m.rows()*count);for(size_t i=0;i<x.size();++i)x[i]=std::sin(i*.013f);auto q=pack_ggml_q8_activations(x.data(),count,m.cols(),false);
 m.multiply_q8(q.data(),a.data(),count);packed.multiply_q8(q.data(),b.data(),count);double err=0;for(size_t i=0;i<a.size();++i)err=std::max(err,std::abs(double(a[i])-b[i]));if(err>1e-4)return 1;
 std::vector<double> times[2];for(int r=0;r<12;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto t=Clock::now();(mode?packed:m).multiply_q8(q.data(),b.data(),count);times[mode].push_back(std::chrono::duration<double,std::milli>(Clock::now()-t).count());}for(int mode=0;mode<2;++mode){auto z=times[mode];std::sort(z.begin(),z.end());std::cout<<"tokens="<<count<<" packed="<<mode<<" median_ms="<<(z[5]+z[6])/2<<" max_abs="<<err<<" pack_ms="<<pack_ms<<" samples=";for(auto v:times[mode])std::cout<<v<<',';std::cout<<'\n';}}}

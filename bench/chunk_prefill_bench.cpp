#include "engine/llama_model.h"
#include "engine/trace.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
int main(int argc,char**argv){if(argc!=2)return 2;for(bool q8:{false,true}){
 engine::cpu::LlamaModel a(argv[1],64,512ull<<20),b(argv[1],64,512ull<<20);for(auto*m:{&a,&b}){m->set_threads(2);m->set_fused_ffn(true);m->set_fused_qkv(true);m->set_q8_activations(q8);}
 std::vector<int32_t> ids(32);for(size_t i=0;i<ids.size();++i)ids[i]=1+(i*97+17)%(a.vocab_size()-1);
 auto run=[&](int mode){auto&m=mode?b:a;m.reset();std::vector<float> ret;for(size_t i=0;i<32;i+=8){std::vector<int32_t> chunk(ids.begin()+i,ids.begin()+i+8);ret=m.prefill(chunk,mode==0||i==24);}return ret;};
 auto ref=run(0),out=run(1);double e=0;for(size_t i=0;i<ref.size();++i)e=std::max(e,std::abs(double(ref[i])-out[i]));
 engine::cpu::Trace trace;b.set_trace(&trace);run(1);b.set_trace(nullptr);if(trace.entries[static_cast<size_t>(engine::cpu::TraceOp::Head)].calls!=1)throw 1;
 for(int i=0;i<2;++i){run(0);run(1);}std::vector<double> times[2];double checks[2]={};for(int r=0;r<11;++r)for(int j=0;j<2;++j){int m=(r+j)%2;auto start=std::chrono::steady_clock::now();auto y=run(m);auto end=std::chrono::steady_clock::now();times[m].push_back(std::chrono::duration<double,std::milli>(end-start).count());checks[m]+=y[r];}
 for(int m=0;m<2;++m){auto s=times[m];std::sort(s.begin(),s.end());std::cout<<"q8="<<q8<<" skip_intermediate_heads="<<m<<" median_ms="<<s[5]<<" samples=";for(auto t:times[m])std::cout<<t<<',';std::cout<<" max_abs="<<e<<" checksum="<<checks[m]<<'\n';}
}}

#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
int main(int argc,char**argv){if(argc!=2)return 2;for(bool q8:{false,true}){
 engine::cpu::LlamaModel a(argv[1],64,512ull<<20),b(argv[1],64,512ull<<20);for(auto*m:{&a,&b}){m->set_threads(2);m->set_q8_activations(q8);}b.set_decode_ffn_parallel(true);
 std::vector<int32_t> prefix(16),tokens(16);for(size_t i=0;i<16;++i){prefix[i]=1+(i*97+17)%(a.vocab_size()-1);tokens[i]=1+(i*53+271)%(a.vocab_size()-1);}
 auto run=[&](int mode,bool timed){auto&m=mode?b:a;m.reset();m.prefill(prefix);auto start=std::chrono::steady_clock::now();std::vector<float> out;for(auto id:tokens)out=m.decode(id);auto end=std::chrono::steady_clock::now();return std::make_pair(out,timed?std::chrono::duration<double,std::milli>(end-start).count():0.);};
 auto ref=run(0,false).first,test=run(1,false).first;double max=0;for(size_t i=0;i<ref.size();++i)max=std::max(max,std::abs(double(ref[i])-test[i]));std::vector<double> times[2];double checks[2]={};for(int r=0;r<10;++r)for(int j=0;j<2;++j){int m=(r+j)%2;auto res=run(m,true);times[m].push_back(res.second);checks[m]+=res.first[r];}
 for(int m=0;m<2;++m){auto s=times[m];std::sort(s.begin(),s.end());std::cout<<"q8="<<q8<<" decode_ffn_parallel="<<m<<" median_ms="<<(s[4]+s[5])/2<<" samples=";for(auto t:times[m])std::cout<<t<<',';std::cout<<" max_abs="<<max<<" checksum="<<checks[m]<<'\n';}
}}

#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
int main(int argc,char**argv){if(argc!=2)return 2;for(bool q8:{false,true}){
 engine::cpu::LlamaModel a(argv[1],64,512ull<<20),b(argv[1],64,512ull<<20),c(argv[1],64,512ull<<20);for(auto*m:{&a,&b,&c}){m->set_threads(2);m->set_q8_activations(q8);}b.set_decode_ffn_parallel(true);c.set_decode_ffn_parallel(true);c.set_decode_ffn_tile_activation(true);
 std::vector<int32_t> prefix(16),tokens(16);for(size_t i=0;i<16;++i){prefix[i]=1+(i*97+17)%(a.vocab_size()-1);tokens[i]=1+(i*53+271)%(a.vocab_size()-1);}
 auto run=[&](int mode){auto&m=mode==0?a:mode==1?b:c;m.reset();m.prefill(prefix);auto start=std::chrono::steady_clock::now();std::vector<float> out;for(auto id:tokens)out=m.decode(id);auto end=std::chrono::steady_clock::now();return std::make_pair(out,std::chrono::duration<double,std::milli>(end-start).count());};
 auto ref=run(0).first;double max=0;for(int mode=1;mode<3;++mode){auto v=run(mode).first;for(size_t i=0;i<v.size();++i)max=std::max(max,std::abs(double(ref[i])-v[i]));}std::vector<double> times[3];double checks[3]={};for(int r=0;r<12;++r)for(int j=0;j<3;++j){int m=(r+j)%3;auto res=run(m);times[m].push_back(res.second);checks[m]+=res.first[r];}
 for(int m=0;m<3;++m){auto s=times[m];std::sort(s.begin(),s.end());std::cout<<"q8="<<q8<<" mode="<<m<<" median_ms="<<(s[5]+s[6])/2<<" samples=";for(auto t:times[m])std::cout<<t<<',';std::cout<<" max_abs="<<max<<" checksum="<<checks[m]<<'\n';}
}}

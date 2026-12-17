#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){if(argc!=2)return 2;try{for(int threads:{1,2}){
 engine::cpu::LlamaModel m(argv[1],64,512ull<<20);m.set_threads(threads);m.set_fused_ffn(true);m.set_fused_qkv(true);m.set_decode_ffn_parallel(true);m.set_packed_head_four(true);if(!m.set_packed_q8_head(true))throw std::runtime_error("packed head unsupported");
 std::vector<int32_t> prefix(16),tokens(16);for(int i=0;i<16;++i){prefix[i]=1+(i*97+17)%(m.vocab_size()-1);tokens[i]=1+(i*53+271)%(m.vocab_size()-1);}
 auto run=[&](bool f16){m.set_decode_iq4_rows2(f16);m.reset();m.prefill(prefix);auto a=Clock::now();std::vector<float> logits;for(auto t:tokens)logits=m.decode(t);auto b=Clock::now();return std::make_pair(logits,std::chrono::duration<double,std::milli>(b-a).count());};
 auto a=run(0).first,b=run(1).first;double err=0;for(size_t i=0;i<a.size();++i)err=std::max(err,std::abs(double(a[i])-b[i]));if(err>1e-4)throw std::runtime_error("IQ4 rows2 mismatch");
 std::vector<double> times[2];for(int r=0;r<12;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;times[mode].push_back(run(mode).second);}
 for(int mode=0;mode<2;++mode){auto s=times[mode];std::sort(s.begin(),s.end());std::cout<<"threads="<<threads<<" iq4_rows2="<<mode<<" median_ms="<<(s[5]+s[6])/2<<" max_abs="<<err<<" samples_ms=";for(auto x:times[mode])std::cout<<x<<',';std::cout<<'\n';}
 }}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

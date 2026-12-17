#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){if(argc!=2)return 2;try{
 engine::cpu::LlamaModel a(argv[1],64,512ull<<20),b(argv[1],64,512ull<<20);
 for(auto*m:{&a,&b}){m->set_threads(2);m->set_fused_ffn(true);m->set_fused_qkv(true);m->set_decode_ffn_parallel(true);if(!m->set_packed_q8_head(true))throw std::runtime_error("head unsupported");}
 b.set_ggml_q8_activations(true);b.set_ggml_q8_head(false);std::vector<int32_t> prefix(32),tokens(16);
 for(int i=0;i<32;++i)prefix[i]=1+(i*97+17)%(a.vocab_size()-1);for(int i=0;i<16;++i)tokens[i]=1+(i*131+23)%(a.vocab_size()-1);
 auto compare=[&](const std::vector<float>&x,const std::vector<float>&y){double e=0;for(size_t i=0;i<x.size();++i)e=std::max(e,std::abs(double(x[i])-y[i]));return e;};
 double max=compare(a.prefill(prefix),b.prefill(prefix));for(auto t:tokens)max=std::max(max,compare(a.decode(t),b.decode(t)));if(!std::isfinite(max))throw std::runtime_error("nonfinite logits");
 std::vector<double> pre[2],dec[2];for(int r=0;r<10;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto&m=mode?b:a;m.reset();auto s=Clock::now();auto out=m.prefill(prefix);auto mid=Clock::now();for(auto t:tokens)out=m.decode(t);auto end=Clock::now();pre[mode].push_back(std::chrono::duration<double,std::milli>(mid-s).count());dec[mode].push_back(std::chrono::duration<double,std::milli>(end-mid).count());}
 for(int mode=0;mode<2;++mode){for(int phase=0;phase<2;++phase){auto v=phase?dec[mode]:pre[mode],z=v;std::sort(z.begin(),z.end());std::cout<<"mode="<<(mode?"ggml-q8-fp32-head":"fp32")<<" phase="<<(phase?"decode16":"prefill32")<<" median_ms="<<(z[4]+z[5])/2<<" max_abs="<<max<<" samples_ms=";for(auto x:v)std::cout<<x<<',';std::cout<<'\n';}}
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

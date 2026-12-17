#include "engine/llama_model.h"
#include "paired_stats.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){if(argc!=2)return 2;try{for(bool ggml:{false,true})for(int threads:{1,2}){
 engine::cpu::LlamaModel a(argv[1],64,512ull<<20),b(argv[1],64,512ull<<20);
 for(auto*m:{&a,&b}){m->set_threads(threads);m->set_fused_ffn(true);m->set_fused_qkv(true);m->set_decode_ffn_parallel(true);if(ggml)m->set_ggml_q8_activations(true);else m->set_q8_activations(true);}
 if(!a.set_integer_q8_head(true) || !b.set_integer_q8_head(true))throw std::runtime_error("integer head unsupported");
 if(a.set_integer_iq4_ffn(true) != b.set_integer_iq4_ffn(true))throw std::runtime_error("IQ4 FFN mismatch");
 a.set_q4k_scale_cache(true);b.set_q4k_scale_cache(true);if(a.set_integer_iq4_qkv(true)!=b.set_integer_iq4_qkv(true))throw std::runtime_error("IQ4 QKV mismatch");auto pack_start=Clock::now();if(!b.set_integer_q5_attention(true))throw std::runtime_error("no Q5 attention");auto pack_end=Clock::now();
 std::vector<int32_t> prefix(32),tokens(16);for(int i=0;i<32;++i)prefix[i]=1+(i*97+17)%(a.vocab_size()-1);for(int i=0;i<16;++i)tokens[i]=1+(i*131+23)%(a.vocab_size()-1);
 double max=0;int top=0,n=0;auto compare=[&](const std::vector<float>&x,const std::vector<float>&y){if(x.size()!=y.size())throw std::runtime_error("size mismatch");for(size_t i=0;i<x.size();++i){if(!std::isfinite(x[i])||!std::isfinite(y[i]))throw std::runtime_error("nonfinite");max=std::max(max,std::abs(double(x[i])-y[i]));}top+=(std::max_element(x.begin(),x.end())-x.begin()==std::max_element(y.begin(),y.end())-y.begin());++n;};
 compare(a.prefill(prefix),b.prefill(prefix));for(auto t:tokens)compare(a.decode(t),b.decode(t));if(!std::isfinite(max))throw std::runtime_error("FFN parity nonfinite");
 std::vector<double> pre[2],dec[2];for(int r=0;r<30;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto&m=mode?b:a;m.reset();auto s=Clock::now();auto out=m.prefill(prefix);auto mid=Clock::now();for(auto t:tokens)out=m.decode(t);auto end=Clock::now();pre[mode].push_back(std::chrono::duration<double,std::milli>(mid-s).count());dec[mode].push_back(std::chrono::duration<double,std::milli>(end-mid).count());}
 for(int mode=0;mode<2;++mode)for(int phase=0;phase<2;++phase){auto v=phase?dec[mode]:pre[mode],z=v;std::sort(z.begin(),z.end());std::cout<<"activation="<<(ggml?"ggml":"legacy")<<" threads="<<threads<<" packed_q5="<<mode<<" phase="<<(phase?"decode16":"prefill32")<<" median_ms="<<paired_stats::median(z)<<" max_abs="<<max<<" top1="<<top<<'/'<<n<<" packed_bytes="<<(mode?b.integer_q5_attention_bytes():0)<<" pack_ms="<<(mode?std::chrono::duration<double,std::milli>(pack_end-pack_start).count():0)<<" samples=";for(auto v_:v)std::cout<<v_<<',';std::cout<<'\n';}
 std::cout<<"paired_context activation="<<(ggml?"ggml":"legacy")<<" threads="<<threads<<'\n';paired_stats::report("prefill32",pre[0],pre[1]);paired_stats::report("decode16",dec[0],dec[1]);
 }}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

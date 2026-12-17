#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){if(argc!=2)return 2;try{
 for(int threads:{1,2,3,4})for(int prefix:{0,3,17}){
  engine::cpu::LlamaModel a(argv[1],64,512ull<<20),b(argv[1],64,512ull<<20);a.set_threads(threads);b.set_threads(threads);a.set_ggml_q8_activations(true);b.set_ggml_q8_activations(true);a.set_decode_ffn_parallel(true);b.set_decode_ffn_parallel(true);if(a.set_integer_iq4_ffn(true)!=b.set_integer_iq4_ffn(true) || a.set_integer_iq4_qkv(true)!=b.set_integer_iq4_qkv(true))throw std::runtime_error("IQ4 setup mismatch");
  if(!b.set_integer_q5_attention(true))throw std::runtime_error("no Q5 attention");const auto qbytes=b.integer_q5_attention_bytes();if(!qbytes || !b.set_integer_q5_attention(true) || b.integer_q5_attention_bytes()!=qbytes)throw std::runtime_error("qkv setup");
  if(!a.set_integer_q8_head(true) || !b.set_integer_q8_head(true))throw std::runtime_error("integer head unsupported");
  if(!a.set_packed_q8_head(true))throw std::runtime_error("packed head unsupported");a.set_packed_head_four(true);b.set_packed_head_four(true);
  if(!b.set_packed_q8_head(true))throw std::runtime_error("packed head unsupported");const auto bytes=b.packed_q8_head_bytes();if(!bytes || !b.set_packed_q8_head(true)||bytes!=b.packed_q8_head_bytes())throw std::runtime_error("packed head setup");
  std::vector<int32_t> ids(prefix);for(int i=0;i<prefix;++i)ids[i]=1+(i*73+17)%(a.vocab_size()-1);double max=0;int match=0;
  auto compare=[&](const std::vector<float>&x,const std::vector<float>&y){if(x.size()!=y.size())throw std::runtime_error("size mismatch");for(size_t i=0;i<x.size();++i){if(!std::isfinite(x[i])||!std::isfinite(y[i]))throw std::runtime_error("nonfinite");max=std::max(max,std::abs(double(x[i])-y[i]));}match+=std::max_element(x.begin(),x.end())-x.begin()==std::max_element(y.begin(),y.end())-y.begin();};
  if(prefix)compare(a.prefill(ids),b.prefill(ids));for(int i=0;i<8;++i){int32_t id=1+(i*101+97)%(a.vocab_size()-1);compare(a.decode(id),b.decode(id));}
  std::cout<<"threads="<<threads<<" prefix="<<prefix<<" max_abs="<<max<<" top1_match="<<match<<"/"<<(8+(prefix>0))<<" bytes="<<bytes<<'\n';if(max!=0 || match!=8+(prefix>0))throw std::runtime_error("head mismatch");
  if(!b.set_integer_q5_attention(false)||b.integer_q5_attention_bytes()!=0)throw std::runtime_error("qkv release");
  a.set_packed_q8_head(false);if(!b.set_packed_q8_head(false)||b.packed_q8_head_bytes()!=0)throw std::runtime_error("head release failed");auto x=a.decode(42),y=b.decode(42);for(size_t i=0;i<x.size();++i)if(std::abs(x[i]-y[i])>1e-5)throw std::runtime_error("head release changed state");
 }
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

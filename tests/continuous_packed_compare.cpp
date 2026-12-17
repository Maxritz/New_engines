// Compare FP32-activation continuous decoding with and without packed Q8 head.
#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
static void noop_observer(void*,const char*,std::size_t,const float*,std::size_t) {}
static double nll(const std::vector<float>& logits,std::size_t target){
 const float m=*std::max_element(logits.begin(),logits.end());double z=0;for(float v:logits)z+=std::exp(double(v)-m);return double(m)+std::log(z)-logits[target];
}
int main(int argc,char** argv){try{
 if(argc!=2){std::cerr<<"usage: continuous_packed_compare MODEL.gguf\n";return 2;}
 engine::cpu::LlamaModel base(argv[1],256,512ull<<20),packed(argv[1],256,512ull<<20),observed(argv[1],256,512ull<<20);
 base.set_threads(2);packed.set_threads(2);if(!packed.set_packed_q8_head(true))throw std::runtime_error("packed head unavailable");
 observed.set_threads(2);if(!observed.set_packed_q8_head(true))throw std::runtime_error("packed head unavailable");
 observed.set_tensor_observer(noop_observer);
 for(int i=0;i<4;++i){base.create_sequence(i);packed.create_sequence(i);observed.create_sequence(i);}
 std::size_t values=0,bad=0,agree=0,total=0;double maxerr=0,mean_base=0,mean_packed=0;
 for(int t=0;t<32;++t){std::vector<engine::cpu::SequenceToken> request;for(int i=0;i<4;++i)request.push_back({std::uint64_t(i),std::int32_t(1+(t*131+i*71+17)%(base.vocab_size()-1))});
  auto a=base.decode_sequences(request),b=packed.decode_sequences(request),c=observed.decode_sequences(request);
  for(int i=0;i<4;++i)if(b[i].size()!=c[i].size() || std::memcmp(b[i].data(),c[i].data(),b[i].size()*sizeof(float)))throw std::runtime_error("direct packed output differs from observed path");
  for(int i=0;i<4;++i){const auto target=std::size_t(1+((t+1)*131+i*71+17)%(base.vocab_size()-1));mean_base+=nll(a[i],target);mean_packed+=nll(b[i],target);
   agree+=std::max_element(a[i].begin(),a[i].end())-a[i].begin()==std::max_element(b[i].begin(),b[i].end())-b[i].begin();++total;
   for(std::size_t j=0;j<a[i].size();++j){auto x=a[i][j],y=b[i][j];double d=std::abs(double(x)-y);if(!std::isfinite(x)||!std::isfinite(y)||d>0.0005+0.0002*std::abs(double(x)))++bad;maxerr=std::max(maxerr,d);++values;}
  }
 }
 std::cout<<"direct_vs_observed=bit_identical tokens="<<total<<" values="<<values<<" max_abs="<<maxerr<<" failures="<<bad<<" top1_agreement="<<agree<<"/"<<total<<" teacher_forced_nll_base="<<mean_base/total<<" packed="<<mean_packed/total<<" delta="<<(mean_packed-mean_base)/total<<" packed_bytes="<<packed.packed_q8_head_bytes()<<'\n';
 return bad || agree!=total ? 1 : 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}}

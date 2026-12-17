#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){if(argc!=2)return 2;try{
 for(int threads:{1,2,3,4})for(bool q8:{false,true})for(bool tiled:{false,true})for(int prefix:{0,3,17}){
  engine::cpu::LlamaModel base(argv[1],64,512ull<<20),test(argv[1],64,512ull<<20);base.set_threads(threads);test.set_threads(threads);base.set_q8_activations(q8);test.set_q8_activations(q8);test.set_decode_ffn_parallel(true);test.set_decode_ffn_tile_activation(tiled);
  std::vector<int32_t> ids(prefix);for(int i=0;i<prefix;++i)ids[i]=1+((i*73+17)%(base.vocab_size()-1));if(prefix){base.prefill(ids);test.prefill(ids);}
  double max=0;for(int i=0;i<8;++i){auto id=1+((i*101+97)%(base.vocab_size()-1));auto a=base.decode(id),b=test.decode(id);for(size_t j=0;j<a.size();++j){if(!std::isfinite(a[j])||!std::isfinite(b[j]))throw std::runtime_error("non-finite");max=std::max(max,std::abs(double(a[j])-b[j]));}}
  std::cout<<"threads="<<threads<<" q8="<<q8<<" tiled="<<tiled<<" prefix="<<prefix<<" max_abs="<<max<<'\n';if(max>1e-5)throw std::runtime_error("decode FFN mismatch");
 }
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

// Four-stream, four-tick exact workload; full-logit bit hash, no tracing.
#include "engine/llama_model.h"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <fstream>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){try{if(argc!=2 && argc!=3)return 2;LlamaModel model(argv[1],256,512ull<<20);model.set_threads(2);for(int i=0;i<4;++i)model.create_sequence(i);std::uint64_t expected=0;
 for(int round=0;round<8;++round){for(int i=0;i<4;++i)model.reset_sequence(i);std::uint64_t hash=14695981039346656037ull;std::vector<std::vector<float>> outputs;auto start=Clock::now();
  for(int tick=0;tick<4;++tick){std::vector<SequenceToken> req;for(int i=0;i<4;++i)req.push_back({std::uint64_t(i),std::int32_t(1+(tick*131+i*71+17)%(model.vocab_size()-1))});auto logits=model.decode_sequences(req);for(auto& row:logits)outputs.push_back(std::move(row));}
  const double elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();for(const auto& row:outputs)for(float v:row){std::uint32_t bits;std::memcpy(&bits,&v,4);for(int b=0;b<4;++b){hash^=(bits>>(8*b))&255;hash*=1099511628211ull;}}if(!round && argc==3){std::ofstream f(argv[2],std::ios::binary);if(!f)throw std::runtime_error("cannot open dump");for(const auto& row:outputs)f.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(float));if(!f)throw std::runtime_error("cannot write dump");}if(!round)expected=hash;else{if(hash!=expected)throw std::runtime_error("round hash mismatch");std::cout<<"round="<<round<<" elapsed_ms="<<elapsed<<" logits_fnv64="<<hash<<'\n';}}
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

// Four-stream, four-tick exact workload; full-logit bit hash, no tracing.
#include "engine/llama_model.h"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <fstream>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){try{if(argc<2)return 2;bool scratch=false,offload=false,predict=false;std::size_t split=0;const char* dump=nullptr;for(int i=2;i<argc;++i){if(std::string(argv[i])=="--scratch")scratch=true;else if(std::string(argv[i])=="--offload")offload=true;else if(std::string(argv[i])=="--predict")predict=true;else if(std::string(argv[i]).rfind("--split=",0)==0)split=std::stoull(std::string(argv[i]).substr(8));else if(!dump)dump=argv[i];else return 2;}if((predict||split)&&!offload)return 2;auto instance=offload?std::make_unique<LlamaModel>(argv[1],256,512ull<<20,CpuExpertOffload{1ull<<20,predict,split,false}):std::make_unique<LlamaModel>(argv[1],256,512ull<<20);auto& model=*instance;model.set_threads(2);if(scratch)model.set_moe_scratch_limit(64ull<<20);for(int i=0;i<4;++i)model.create_sequence(i);std::uint64_t expected=0;
 for(int round=0;round<8;++round){for(int i=0;i<4;++i)model.reset_sequence(i);std::uint64_t hash=14695981039346656037ull;std::vector<std::vector<float>> outputs;auto start=Clock::now();
  for(int tick=0;tick<4;++tick){std::vector<SequenceToken> req;for(int i=0;i<4;++i)req.push_back({std::uint64_t(i),std::int32_t(1+(tick*131+i*71+17)%(model.vocab_size()-1))});auto logits=model.decode_sequences(req);for(auto& row:logits)outputs.push_back(std::move(row));}
  const double elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();for(const auto& row:outputs)for(float v:row){std::uint32_t bits;std::memcpy(&bits,&v,4);for(int b=0;b<4;++b){hash^=(bits>>(8*b))&255;hash*=1099511628211ull;}}if(!round && dump){std::ofstream f(dump,std::ios::binary);if(!f)throw std::runtime_error("cannot open dump");for(const auto& row:outputs)f.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(float));if(!f)throw std::runtime_error("cannot write dump");}if(!round)expected=hash;else{if(hash!=expected)throw std::runtime_error("round hash mismatch");std::cout<<"round="<<round<<" elapsed_ms="<<elapsed<<" logits_fnv64="<<hash<<'\n';}}
if(offload){model.wait_expert_prefetch();auto st=model.expert_cache_stats();std::cout<<"cache_hits="<<st.hits<<" cache_misses="<<st.misses<<" cache_resident="<<st.resident_bytes<<" cache_peak="<<st.peak_resident_bytes<<" hint_reads="<<st.prefetch_reads<<" hint_hits="<<st.prefetch_hits<<'\n';}
if(scratch){auto st=model.moe_scratch_stats();std::cout<<"scratch_retained="<<st.retained_bytes<<" scratch_peak="<<st.peak_bytes<<" scratch_reuse_calls="<<st.reused_calls<<" scratch_evictions="<<st.evictions<<'\n';}
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

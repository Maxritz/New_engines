// Compare traced and untraced continuous execution. Timings are nested, not additive.
#include "engine/llama_model.h"
#include <chrono>
#include <iostream>
#include <vector>
#include <string>
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) {
 if(argc<2 || argc>3){std::cerr<<"usage: continuous_trace MODEL.gguf [--packed-head]\n";return 2;}
 try {
  engine::cpu::LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);for(int i=2;i<argc;++i){if(std::string(argv[i])=="--packed-head"){if(!m.set_packed_q8_head(true))throw std::runtime_error("packed head unavailable");}else throw std::invalid_argument("unknown option");}for(int i=0;i<4;++i)m.create_sequence(i);
  const char* names[]={"embed","q","k","v","attention","attn_out","gate","up","down","head","rope","ffn_fused","pack","qkv_fused","scratch","norm","pool_wait","moe_routing_nested","moe_expert_critical_nested","moe_expert_worker_sum_nested"};
  engine::cpu::Trace floor; auto begin=Clock::now();for(int i=0;i<256000;++i){engine::cpu::TraceScope scope(&floor,engine::cpu::TraceOp::Embed);}auto end=Clock::now();
  std::cout<<"floor_ns="<<std::chrono::duration<double,std::nano>(end-begin).count()/256000<<'\n';
  double checksum=0;
  for(int r=0;r<6;++r)for(int mode=0;mode<2;++mode){bool tracing=(r+mode)%2;engine::cpu::Trace trace;m.set_trace(tracing?&trace:nullptr);for(int i=0;i<4;++i)m.reset_sequence(i);
    auto a=Clock::now();for(int t=0;t<32;++t){std::vector<engine::cpu::SequenceToken> request;for(int i=0;i<4;++i)request.push_back({std::uint64_t(i),std::int32_t(1+(t*131+i*71+17)%(m.vocab_size()-1))});auto logits=m.decode_sequences(request);checksum+=logits.back()[0];}auto b=Clock::now();m.set_trace(nullptr);
    if(!r)continue;std::cout<<"round="<<r<<" tracing="<<tracing<<" elapsed_ms="<<std::chrono::duration<double,std::milli>(b-a).count()<<" checksum="<<checksum<<'\n';
    if(tracing)for(std::size_t i=0;i<trace.entries.size();++i)if(trace.entries[i].calls)std::cout<<"op="<<names[i]<<" calls="<<trace.entries[i].calls<<" ms="<<trace.entries[i].nanoseconds/1e6<<'\n';
  }
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

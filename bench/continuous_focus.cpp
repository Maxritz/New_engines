// Focused four-stream trace; nested worker/wait counters are not additive.
#include "engine/llama_model.h"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){if(argc!=2){std::cerr<<"usage: continuous_focus MODEL\n";return 2;}try{
 engine::cpu::LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);for(int i=0;i<4;++i)m.create_sequence(i);
 const char* names[]={"embed","q","k","v","attention","attn_out","gate","up","down","head","rope","moe_ffn","pack","qkv","scratch","norm","pool_wait_nested","routing_nested","expert_critical_nested","expert_worker_sum_nested"};
 double checksum=0;for(int r=0;r<5;++r){for(int i=0;i<4;++i)m.reset_sequence(i);engine::cpu::Trace tr;m.set_trace(r?&tr:nullptr);auto a=Clock::now();for(int t=0;t<4;++t){std::vector<engine::cpu::SequenceToken> req;for(int i=0;i<4;++i)req.push_back({std::uint64_t(i),std::int32_t(1+(t*131+i*71+17)%(m.vocab_size()-1))});auto z=m.decode_sequences(req);checksum+=z.back()[0];}auto b=Clock::now();m.set_trace(nullptr);if(!r)continue;std::cout<<"round="<<r<<" elapsed_ms="<<std::chrono::duration<double,std::milli>(b-a).count();for(std::size_t i=0;i<tr.entries.size();++i)std::cout<<' '<<names[i]<<"_ms="<<tr.entries[i].nanoseconds/1e6;for(std::size_t i=0;i<tr.moe_expert_batch_histogram.size();++i)std::cout<<" expert_batch_"<<(i==4?"5plus":std::to_string(i+1))<<'='<<tr.moe_expert_batch_histogram[i];std::cout<<" routed_slots="<<tr.moe_routed_slots<<'\n';}std::cout<<"checksum="<<checksum<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

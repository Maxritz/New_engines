// Optional same-checkpoint resident two-expert GGML-Q8 graph regression.
// Usage: moe_q8_real_state_test model.gguf [--working-set MB]
// (Default working set is 512 MiB; on a memory-tight shared box pass a smaller
// one. This test holds THREE resident model copies at once and is intended for
// machines with headroom for the whole model plus workspace; the accepted
// working set on a small shared box is recorded in docs/evidence/run107.)
#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
int main(int argc,char**argv){try{
    if(argc<2 || argc>4) throw std::invalid_argument("usage: moe_q8_real_state_test model.gguf [--working-set MB]");
    std::uint64_t weight_budget = 512ull<<20;
    int i = 2;
    if (argc == 4) {
        std::string arg = argv[2];
        if (arg == "--working-set") weight_budget = std::stoull(argv[3]) << 20;
        else throw std::invalid_argument("usage: moe_q8_real_state_test model.gguf [--working-set MB]");
    } else if (argc == 3) {
        throw std::invalid_argument("usage: moe_q8_real_state_test model.gguf [--working-set MB]");
    }
    engine::cpu::LlamaModel batch(argv[1],16,weight_budget),serial(argv[1],16,weight_budget),parallel(argv[1],16,weight_budget);
    for(auto*m:{&batch,&serial,&parallel})m->set_ggml_q8_activations(true);
    parallel.set_threads(2);
    std::vector<int> ids{1,18,35,52};
    auto b=batch.prefill(ids);
    std::vector<float>s,p;
    for(int id:ids){s=serial.decode(id);p=parallel.decode(id);}
    double e=0,parallel_e=0;
    for(std::size_t i=0;i<s.size();++i){e=std::max(e,std::abs(double(s[i])-b[i]));parallel_e=std::max(parallel_e,std::abs(double(s[i])-p[i]));}
    std::cout<<"prefill_vs_decode_max="<<e<<" threads_max="<<parallel_e<<'\n';
    if(e>1e-4||parallel_e>1e-4)throw std::runtime_error("GGML-Q8 resident expert graph mismatch");
    serial.rewind(2);parallel.rewind(2);
    for(int id:{35,52}){s=serial.decode(id);p=parallel.decode(id);}
    for(std::size_t i=0;i<s.size();++i)if(std::abs(s[i]-p[i])>1e-4)throw std::runtime_error("rewind mismatch");
    std::cout<<"GGML-Q8 prefill/decode, 1/2 threads and rewind passed\n";
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

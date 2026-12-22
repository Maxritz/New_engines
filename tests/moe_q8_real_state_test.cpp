// Optional same-checkpoint resident two-expert GGML-Q8 graph regression.
#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){try{if(argc!=2)throw std::invalid_argument("usage: moe_q8_real_state_test model.gguf");engine::cpu::LlamaModel batch(argv[1],16,512ull<<20),serial(argv[1],16,512ull<<20),parallel(argv[1],16,512ull<<20);for(auto*m:{&batch,&serial,&parallel})m->set_ggml_q8_activations(true);parallel.set_threads(2);std::vector<int> ids{1,18,35,52};auto b=batch.prefill(ids);std::vector<float>s,p;for(int id:ids){s=serial.decode(id);p=parallel.decode(id);}double e=0,parallel_e=0;for(std::size_t i=0;i<s.size();++i){e=std::max(e,std::abs(double(s[i])-b[i]));parallel_e=std::max(parallel_e,std::abs(double(s[i])-p[i]));}std::cout<<"prefill_vs_decode_max="<<e<<" threads_max="<<parallel_e<<'\n';if(e>1e-4||parallel_e>1e-4)throw std::runtime_error("GGML-Q8 resident expert graph mismatch");serial.rewind(2);parallel.rewind(2);for(int id:{35,52}){s=serial.decode(id);p=parallel.decode(id);}for(std::size_t i=0;i<s.size();++i)if(std::abs(s[i]-p[i])>1e-4)throw std::runtime_error("rewind mismatch");std::cout<<"GGML-Q8 prefill/decode, 1/2 threads and rewind passed\n";return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

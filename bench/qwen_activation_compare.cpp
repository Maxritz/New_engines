// Opt-in approximate partial GGML-Q8 activation probe on fixed token IDs.
// No quality or speed claim beyond this short workload; prints all-logit error.
#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){try{
    if(argc!=2)throw std::invalid_argument("usage: qwen_activation_compare MODEL.gguf");
    constexpr int streams=4,ticks=4;engine::cpu::LlamaModel exact(argv[1],256,512ull<<20),q8(argv[1],256,512ull<<20);
    exact.set_threads(2);q8.set_threads(2);q8.set_ggml_q8_activations(true);
    for(int i=0;i<streams;++i){exact.create_sequence(i);q8.create_sequence(i);}
    double e_ms=0,q_ms=0,max_abs=0,squared=0,ref_squared=0;std::size_t count=0,top_changed=0;
    for(int tick=0;tick<ticks;++tick){
        std::vector<engine::cpu::SequenceToken> in;for(int i=0;i<streams;++i)in.push_back({std::uint64_t(i),std::int32_t(1+(tick*131+i*71+17)%(exact.vocab_size()-1))});
        std::vector<std::vector<float>> a,b;
        auto run=[&](auto& model,auto& out,double& ms){const auto start=Clock::now();out=model.decode_sequences(in);ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
        if(tick%2){run(q8,b,q_ms);run(exact,a,e_ms);}else{run(exact,a,e_ms);run(q8,b,q_ms);}
        for(int i=0;i<streams;++i){if(a[i].size()!=b[i].size())throw std::runtime_error("logit size mismatch");
            top_changed+=std::max_element(a[i].begin(),a[i].end())-a[i].begin()!=std::max_element(b[i].begin(),b[i].end())-b[i].begin();
            for(std::size_t j=0;j<a[i].size();++j){if(!std::isfinite(a[i][j]) || !std::isfinite(b[i][j]))throw std::runtime_error("nonfinite logits");const double d=double(b[i][j])-a[i][j];max_abs=std::max(max_abs,std::abs(d));squared+=d*d;ref_squared+=double(a[i][j])*a[i][j];++count;}
        }
    }
    std::cout<<"streams="<<streams<<" ticks="<<ticks<<" threads=2 logit_values="<<count<<" top1_changed="<<top_changed<<" max_abs="<<max_abs<<" relative_rms="<<std::sqrt(squared/ref_squared)<<" exact_ms="<<e_ms<<" approx_ms="<<q_ms<<" (cold, no warmup; not a benchmark)\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

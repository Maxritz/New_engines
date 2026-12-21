// Complete cross-stream generation vs target-only; model load/prefix excluded.
#include "engine/speculative.h"
#include "engine/gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
using Clock=std::chrono::steady_clock;
static int sample(const std::vector<float>& z,std::mt19937_64& rng){
    auto m=*std::max_element(z.begin(),z.end());std::vector<double> p(z.size());double sum=0,c=0;
    for(std::size_t i=0;i<z.size();++i){p[i]=std::exp(double(z[i])-m);sum+=p[i];}
    double threshold=std::uniform_real_distribution<double>(0.,1.)(rng)*sum;
    for(std::size_t i=0;i<p.size();++i){c+=p[i];if(threshold<c)return int(i);}return int(p.size()-1);
}
int main(int argc,char** argv){try{
    if(argc!=3)throw std::invalid_argument("usage: stream_generation_bench TARGET DRAFT");
    auto tok=[](const char* p){return engine::gguf::read_string_array(p,"tokenizer.ggml.tokens",1000000,256ull<<20);};
    if(tok(argv[1])!=tok(argv[2]) || engine::gguf::read_float_array(argv[1],"tokenizer.ggml.scores",1000000)!=engine::gguf::read_float_array(argv[2],"tokenizer.ggml.scores",1000000) || engine::gguf::read_int32_array(argv[1],"tokenizer.ggml.token_type",1000000)!=engine::gguf::read_int32_array(argv[2],"tokenizer.ggml.token_type",1000000))throw std::runtime_error("incompatible tokenizers");
    LlamaModel target(argv[1],32,512ull<<20),draft(argv[2],32,512ull<<20);target.set_threads(2);draft.set_threads(2);
    constexpr int count=4,budget=4,rounds=6,trials=10,depth=2;
    for(int i=0;i<count;++i){target.create_sequence(i);draft.create_sequence(i);}
    for(int round=0;round<rounds;++round){double elapsed[2]={};std::size_t accepted=0,steps=0,checksums[2]={};
        for(int trial=0;trial<trials;++trial)for(int j=0;j<2;++j){const int mode=(round+trial+j)%2;
            for(int i=0;i<count;++i){target.reset_sequence(i);draft.reset_sequence(i);}
            std::vector<SequenceToken> batch;for(int i=0;i<count;++i)batch.push_back({std::uint64_t(i),23+i});
            auto p=target.decode_sequences(batch);std::vector<SpeculativeStream> streams;
            if(mode){auto q=draft.decode_sequences(batch);for(int i=0;i<count;++i)streams.push_back({std::uint64_t(i),p[i],q[i]});}
            std::mt19937_64 rng(12345+round*trials+trial);auto start=Clock::now();
            if(mode){auto out=speculative_generate_streams(target,draft,streams,std::vector<std::size_t>(count,budget),depth,{},rng);
                for(const auto& x:out){if(x.tokens.size()!=budget)throw std::runtime_error("budget mismatch");accepted+=x.accepted;steps+=x.steps;for(auto t:x.tokens)checksums[mode]+=t+1;}}
            else for(int tick=0;tick<budget;++tick){batch.clear();for(int i=0;i<count;++i){auto t=sample(p[i],rng);checksums[mode]+=t+1;batch.push_back({std::uint64_t(i),t});}p=target.decode_sequences(batch);}
            elapsed[mode]+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        }
        if(round)for(int mode=0;mode<2;++mode)std::cout<<"round="<<round<<" mode="<<(mode?"stream_spec":"target_only")<<" streams="<<count<<" ticks="<<budget<<" trials="<<trials<<" ms_per_workload="<<elapsed[mode]/trials<<" accepted="<<(mode?accepted:0)<<" steps="<<(mode?steps:0)<<" checksum="<<checksums[mode]<<'\n';
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

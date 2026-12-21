// Complete cross-stream generation vs target-only; model load/prefix excluded.
#include "engine/parallel_speculative.h"
#include "engine/gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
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
    if(argc<3 || argc>6)throw std::invalid_argument("usage: stream_generation_bench TARGET DRAFT [--fixture] [--offload] [--lookahead]");
    bool fixture=false,offload=false,lookahead=false;for(int i=3;i<argc;++i){if(std::string(argv[i])=="--fixture")fixture=true;else if(std::string(argv[i])=="--offload")offload=true;else if(std::string(argv[i])=="--lookahead")lookahead=true;else throw std::invalid_argument("unknown option");}if(lookahead && !offload)throw std::invalid_argument("lookahead requires offload");
    if(fixture && std::string(argv[1])!=argv[2])throw std::invalid_argument("fixture mode requires identical model paths");
    auto tok=[](const char* p){return engine::gguf::read_string_array(p,"tokenizer.ggml.tokens",1000000,256ull<<20);};
    if(!fixture && (tok(argv[1])!=tok(argv[2]) || engine::gguf::read_float_array(argv[1],"tokenizer.ggml.scores",1000000)!=engine::gguf::read_float_array(argv[2],"tokenizer.ggml.scores",1000000) || engine::gguf::read_int32_array(argv[1],"tokenizer.ggml.token_type",1000000)!=engine::gguf::read_int32_array(argv[2],"tokenizer.ggml.token_type",1000000)))throw std::runtime_error("incompatible tokenizers");
    auto ptr=offload?std::make_unique<LlamaModel>(argv[1],32,512ull<<20,CpuExpertOffload{1ull<<20,false,0,lookahead}):std::make_unique<LlamaModel>(argv[1],32,512ull<<20);auto& target=*ptr;LlamaModel draft(argv[2],32,512ull<<20);target.set_threads(2);draft.set_threads(2);ThreadPool pool(2);
    constexpr int count=4,budget=4,rounds=6,trials=10,depth=2;
    for(int i=0;i<count;++i){target.create_sequence(i);draft.create_sequence(i);}
    for(int round=0;round<rounds;++round){double elapsed[3]={};std::size_t accepted[3]={},steps[3]={},checksums[3]={};
        for(int trial=0;trial<trials;++trial)for(int j=0;j<3;++j){const int mode=(round+trial+j)%3;
            for(int i=0;i<count;++i){target.reset_sequence(i);draft.reset_sequence(i);}
            std::vector<SequenceToken> batch;for(int i=0;i<count;++i)batch.push_back({std::uint64_t(i),23+i});
            auto p=target.decode_sequences(batch);std::vector<SpeculativeStream> streams;
            if(mode){auto q=draft.decode_sequences(batch);for(int i=0;i<count;++i)streams.push_back({std::uint64_t(i),p[i],q[i]});}
            std::mt19937_64 rng(12345+round*trials+trial);auto start=Clock::now();
            if(mode){auto out=mode==1?speculative_generate_streams(target,draft,streams,std::vector<std::size_t>(count,budget),depth,{},rng):speculative_generate_streams_fused(target,draft,streams,std::vector<std::size_t>(count,budget),depth,{},rng,pool);
                for(const auto& x:out){if(x.tokens.size()!=budget)throw std::runtime_error("budget mismatch");accepted[mode]+=x.accepted;steps[mode]+=x.steps;for(auto t:x.tokens)checksums[mode]+=t+1;}}
            else for(int tick=0;tick<budget;++tick){batch.clear();for(int i=0;i<count;++i){auto t=sample(p[i],rng);checksums[mode]+=t+1;batch.push_back({std::uint64_t(i),t});}p=target.decode_sequences(batch);}
            elapsed[mode]+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        }
        if(round)for(int mode=0;mode<3;++mode)std::cout<<"round="<<round<<" mode="<<(mode==0?"target_only":mode==1?"stream_spec":"fused_spec")<<" streams="<<count<<" ticks="<<budget<<" trials="<<trials<<" ms_per_workload="<<elapsed[mode]/trials<<" accepted="<<accepted[mode]<<" steps="<<steps[mode]<<" checksum="<<checksums[mode]<<'\n';
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

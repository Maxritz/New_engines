// Diagnostic only: activation-energy group masks, not a sparse inference kernel.
#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

struct Probe {
    std::size_t group, batches=0, groups_sum=0, union_sum=0, observations=0;
    double retained_energy=0;
};
static void observe(void* user,const char* name,std::size_t,const float* values,std::size_t count) {
    if(std::strcmp(name,"ffn_swiglu")!=0)return;
    auto& p=*static_cast<Probe*>(user);
    constexpr std::size_t streams=4;
    if(count%streams)throw std::runtime_error("unexpected batch dimension");
    const std::size_t hidden=count/streams;
    if(!hidden)throw std::runtime_error("empty FFN");
    const std::size_t groups=hidden/p.group+(hidden%p.group!=0);
    const std::size_t selected=(groups+1)/2;
    std::vector<bool> used(groups,false);
    for(std::size_t s=0;s<streams;++s) {
        std::vector<double> energies(groups,0);
        for(std::size_t i=0;i<hidden;++i) {
            const double x=values[s*hidden+i];
            if(!std::isfinite(x))throw std::runtime_error("non-finite FFN activation");
            energies[i/p.group]+=x*x;
        }
        std::vector<std::size_t> order(groups);std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return energies[a]>energies[b];});
        const double total=std::accumulate(energies.begin(),energies.end(),0.0);
        double kept=0;for(std::size_t i=0;i<selected;++i){kept+=energies[order[i]];used[order[i]]=true;}
        p.retained_energy+=total>0?kept/total:1.0;++p.observations;
    }
    p.groups_sum+=groups;p.union_sum+=std::count(used.begin(),used.end(),true);++p.batches;
}
int main(int argc,char** argv) {
    if(argc!=3){std::cerr<<"usage: ffn_group_probe MODEL.gguf GROUP_SIZE\n";return 2;}
    try {
        std::string size=argv[2];std::size_t end=0;auto group=std::stoull(size,&end);
        if(end!=size.size() || !group || size[0]=='-' || group>1048576)throw std::invalid_argument("invalid group size");
        Probe p{std::size_t(group)};
        engine::cpu::LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);
        for(int i=0;i<4;++i)m.create_sequence(i);
        m.set_tensor_observer(observe,&p);
        for(int t=0;t<32;++t){
            std::vector<engine::cpu::SequenceToken> req;
            for(int i=0;i<4;++i)req.push_back({std::uint64_t(i),std::int32_t(1+(t*131+i*71+17)%(m.vocab_size()-1))});
            m.decode_sequences(req);
        }
        m.set_tensor_observer(nullptr);
        if(!p.batches)throw std::runtime_error("no dense FFN observations");
        std::cout<<std::fixed<<std::setprecision(6)<<"group_size="<<p.group<<" layer_batches="<<p.batches
                 <<" stream_observations="<<p.observations<<" avg_retained_activation_energy="<<p.retained_energy/p.observations
                 <<" batch_union_group_fraction="<<double(p.union_sum)/p.groups_sum<<'\n';
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

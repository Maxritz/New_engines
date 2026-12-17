// Optional real-model batched prefill vs token-by-token self-consistency test.
#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv) {
    if(argc!=2){std::cerr<<"usage: prefill_real_compare MODEL.gguf\n";return 2;}
    try {
        engine::cpu::LlamaModel batch(argv[1],64,512ULL*1024*1024),seq(argv[1],64,512ULL*1024*1024);
        const auto check=[](const auto& a,const auto& b){
            if(a.size()!=b.size()) throw std::runtime_error("length mismatch");
            double max=0;for(std::size_t i=0;i<a.size();++i){if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("nonfinite");max=std::max(max,double(std::abs(a[i]-b[i])));}
            std::cout<<" max_abs="<<max<<'\n'; if(max>1e-4)throw std::runtime_error("prefill mismatch");
        };
        for(int threads:{1,2}) for(bool fused:{false,true}) for(auto mode:{engine::cpu::PrefillAttention::Strided,engine::cpu::PrefillAttention::TiledOnline}) for(int base:{0,3}) for(int n:{2,3,4,7,16,31,33,60}) {
            if(base+n+1>64) continue;
            if(batch.threads()!=std::size_t(threads))batch.set_threads(threads);
            batch.set_fused_ffn(fused);batch.set_fused_qkv(true);batch.set_prefill_attention(mode);
            batch.reset();seq.reset();
            for(int i=0;i<base;++i) {batch.decode(1+i);seq.decode(1+i);}
            std::vector<std::int32_t> tokens;for(int i=0;i<n;++i)tokens.push_back(1+((i*97+17)%(batch.vocab_size()-1)));
            auto a=batch.prefill(tokens);std::vector<float>b;for(auto t:tokens)b=seq.decode(t);
            std::cout<<"threads="<<threads<<" fused="<<fused<<" mode="<<(mode==engine::cpu::PrefillAttention::Strided?"strided":"tiled")<<" start="<<base<<" count="<<n;check(a,b);
            a=batch.decode(42);b=seq.decode(42);std::cout<<"subsequent_decode";check(a,b);
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

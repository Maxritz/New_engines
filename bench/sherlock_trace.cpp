#include "engine/llama_model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cstdlib>
using namespace engine::cpu;
// Weight cap for loading the model. Override with ENGINE_MAX_WEIGHT_MB=<MiB>.
static std::uint64_t weight_limit_mb(){const char* e=std::getenv("ENGINE_MAX_WEIGHT_MB");if(e){try{const std::uint64_t v=std::stoull(e);if(v>0)return v;}catch(...){}}return 2048;}
using Clock=std::chrono::steady_clock;
static const char* names[]={"embedding","q","k","v","attention+KV","attention-output","gate","up","down","vocab-head","rope-prepare","ffn-gate-up-silu","activation-pack","qkv-fused","scratch-allocation","rms-norm","pool-wait-nested","moe-routing-nested","moe-expert-critical-nested","moe-expert-worker-sum-nested"};
static double elapsed(Clock::time_point a,Clock::time_point b) {return std::chrono::duration<double,std::milli>(b-a).count();}
static void report(const char* phase,int run,const Trace& t) {
    for(std::size_t i=0;i<t.entries.size();++i) {
        const auto& e=t.entries[i];
        std::cout<<"trace phase="<<phase<<" run="<<run<<" op="<<names[i]<<" calls="<<e.calls
                 <<" ms="<<e.nanoseconds/1e6<<" weight_bytes="<<e.weight_bytes<<'\n';
    }
}
int main(int argc,char** argv) {
    if(argc<2){std::cerr<<"usage: sherlock_trace MODEL.gguf [--tiled] [--fused] [--q8-activations|--ggml-q8] [--fused-qkv] [--decode-ffn-parallel] [--packed-head] [--head-four] [--integer-head] [--integer-iq4-ffn] [--integer-iq4-qkv] [--q4k-scale-cache] [--threads N]\n";return 2;}
    bool tiled=false,fused=false,q8=false,ggml_q8=false,qkv=false,decode_ffn=false,packed_head=false,head_four=false,integer_head=false,integer_iq4_ffn=false,integer_iq4_qkv=false,q4k_cache=false;int threads=1;
    for(int i=2;i<argc;++i){std::string opt=argv[i];if(opt=="--tiled" && !tiled)tiled=true;else if(opt=="--fused" && !fused)fused=true;else if(opt=="--q8-activations" && !q8 && !ggml_q8)q8=true;else if(opt=="--ggml-q8" && !q8 && !ggml_q8)ggml_q8=true;else if(opt=="--fused-qkv" && !qkv)qkv=true;else if(opt=="--decode-ffn-parallel" && !decode_ffn)decode_ffn=true;else if(opt=="--packed-head" && !packed_head)packed_head=true;else if(opt=="--head-four" && !head_four)head_four=true;else if(opt=="--integer-head" && !integer_head)integer_head=true;else if(opt=="--integer-iq4-ffn" && !integer_iq4_ffn)integer_iq4_ffn=true;else if(opt=="--integer-iq4-qkv" && !integer_iq4_qkv)integer_iq4_qkv=true;else if(opt=="--q4k-scale-cache" && !q4k_cache)q4k_cache=true;else if(opt=="--threads"&&i+1<argc){try{std::size_t end=0;std::string v=argv[++i];threads=std::stoi(v,&end);if(end!=v.size()||threads<1||threads>64)throw std::invalid_argument("threads");}catch(...){std::cerr<<"invalid threads\n";return 2;}}else {std::cerr<<"unknown option\n";return 2;}}
    try {
        constexpr int n=32,d=16,rounds=4;
        LlamaModel m(argv[1],64,weight_limit_mb()<<20);
        if(integer_iq4_qkv && !m.set_integer_iq4_qkv(true))throw std::runtime_error("integer IQ4 QKV unavailable");if(integer_iq4_ffn && !m.set_integer_iq4_ffn(true))throw std::runtime_error("integer IQ4 FFN unavailable");if(integer_head && !m.set_integer_q8_head(true))throw std::runtime_error("integer head unsupported");m.set_q4k_scale_cache(q4k_cache);m.set_packed_head_four(head_four);m.set_threads(threads);m.set_fused_ffn(fused);if(ggml_q8)m.set_ggml_q8_activations(true);else m.set_q8_activations(q8);m.set_fused_qkv(qkv);m.set_decode_ffn_parallel(decode_ffn);if(packed_head && !m.set_packed_q8_head(true))throw std::runtime_error("packed head unsupported");if(tiled)m.set_prefill_attention(PrefillAttention::TiledOnline);
        std::cout<<"threads="<<threads<<" integer_iq4_qkv="<<integer_iq4_qkv<<" q4k_cache="<<q4k_cache<<" integer_iq4_ffn="<<integer_iq4_ffn<<" integer_head="<<integer_head<<" head_four="<<head_four<<" packed_head="<<packed_head<<" decode_ffn_parallel="<<decode_ffn<<" fused_qkv="<<qkv<<" ggml_q8="<<ggml_q8<<" q8_activations="<<q8<<" fused_ffn="<<fused<<" prefill_attention="<<(tiled?"tiled-online":"strided")<<'\n';
        std::vector<std::int32_t> prefix(n),generated(d);
        for(int i=0;i<n;++i)prefix[i]=1+((i*97+17)%(m.vocab_size()-1));
        for(int i=0;i<d;++i)generated[i]=1+((i*131+23)%(m.vocab_size()-1));
        Trace floor; auto t0=Clock::now();
        for(int j=0;j<1000;++j) for(int i=0;i<256;++i) { TraceScope scope(&floor,TraceOp::Embed); }
        auto t1=Clock::now();
        std::cout<<"floor empty_scopes="<<floor.entries[0].calls<<" recorded_ns_per_scope="<<double(floor.entries[0].nanoseconds)/floor.entries[0].calls
                 <<" wall_ns_per_scope="<<elapsed(t0,t1)*1e6/floor.entries[0].calls<<'\n';
        for(int r=0;r<=rounds;++r) for(int j=0;j<2;++j) {
            bool tracing=(r+j)%2==0;Trace trace;m.set_trace(tracing?&trace:nullptr);m.reset();
            auto start=Clock::now(); auto out=m.prefill(prefix);auto middle=Clock::now();
            const Trace prefill_trace=trace;
            trace.clear();
            for(auto token:generated)out=m.decode(token);auto end=Clock::now();
            if(tracing&&r) { report("prefill",r,prefill_trace); report("decode",r,trace); }
            if(r)std::cout<<"timing traced="<<tracing<<" run="<<r<<" prefill_ms="<<elapsed(start,middle)
                          <<" decode_ms="<<elapsed(middle,end)<<" checksum="<<std::setprecision(10)<<out[0]<<'\n';
            m.set_trace(nullptr);
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

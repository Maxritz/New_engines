// Optional CPU-only comparison against a separately built llama.cpp.
// Fixed token IDs; excludes model load, tokenization, sampling and output rendering.
#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "paired_stats.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) {
    if(argc<2) { std::cerr<<"usage: llama_compare MODEL.gguf [--no-flash|--flash] [--tiled] [--fused|--auto-ffn] [--q8-activations|--ggml-q8] [--fused-qkv] [--decode-ffn-parallel] [--packed-head] [--head-four] [--integer-head] [--integer-iq4-ffn] [--integer-iq4-qkv] [--q4k-scale-cache] [--threads N] [--rounds N] [--prefill N] [--decode N] [--context N] [--strict-context] [--max-weight-mib N] [--integer-q5-attention]\n";return 2; }
    bool auto_ffn=false,strict_context=false,no_flash=false,force_flash=false,tiled=false,fused=false,q8=false,ggml_q8=false,qkv=false,decode_ffn=false,packed_head=false,head_four=false,integer_head=false,integer_iq4_ffn=false,integer_iq4_qkv=false,integer_q5_attention=false,q4k_cache=false;int threads=1,rounds=4,prefix_count=32,decode_count=16,context=64;std::uint64_t max_weight_mib=512;
    for(int i=2;i<argc;++i) {const std::string opt=argv[i];if(opt=="--strict-context" && !strict_context)strict_context=true;else if(opt=="--no-flash" && !no_flash && !force_flash)no_flash=true;else if(opt=="--flash" && !no_flash && !force_flash)force_flash=true;else if(opt=="--tiled" && !tiled)tiled=true;
        else if(opt=="--fused" && !fused && !auto_ffn)fused=true;else if(opt=="--auto-ffn" && !auto_ffn && !fused)auto_ffn=true;else if(opt=="--q8-activations" && !q8 && !ggml_q8)q8=true;else if(opt=="--ggml-q8" && !q8 && !ggml_q8)ggml_q8=true;else if(opt=="--fused-qkv" && !qkv)qkv=true;else if(opt=="--decode-ffn-parallel" && !decode_ffn)decode_ffn=true;else if(opt=="--packed-head" && !packed_head)packed_head=true;else if(opt=="--head-four" && !head_four)head_four=true;else if(opt=="--integer-head" && !integer_head)integer_head=true;else if(opt=="--integer-iq4-ffn" && !integer_iq4_ffn)integer_iq4_ffn=true;else if(opt=="--integer-iq4-qkv" && !integer_iq4_qkv)integer_iq4_qkv=true;else if(opt=="--integer-q5-attention" && !integer_q5_attention)integer_q5_attention=true;else if(opt=="--q4k-scale-cache" && !q4k_cache)q4k_cache=true;else if(opt=="--max-weight-mib" && i+1<argc){try{std::size_t end=0;std::string v=argv[++i];auto x=std::stoull(v,&end);if(end!=v.size() || x<1 || x>1048576)throw std::invalid_argument("memory");max_weight_mib=x;}catch(...){std::cerr<<"invalid weight limit\n";return 2;}}else if((opt=="--prefill" || opt=="--decode" || opt=="--context") && i+1<argc){try{std::size_t end=0;std::string v=argv[++i];int x=std::stoi(v,&end);if(end!=v.size()||x<(opt=="--decode"?0:1)||x>1048576)throw std::invalid_argument("length");if(opt=="--prefill")prefix_count=x;else if(opt=="--decode")decode_count=x;else context=x;}catch(...){std::cerr<<"invalid workload length\n";return 2;}}else if(opt=="--rounds" && i+1<argc) {try {std::size_t end=0;std::string v=argv[++i];rounds=std::stoi(v,&end);if(end!=v.size()||rounds<2||rounds>200)throw std::invalid_argument("rounds");}catch(...){std::cerr<<"invalid rounds\n";return 2;}}else if(opt=="--threads" && i+1<argc) {try {std::size_t end=0;std::string v=argv[++i];threads=std::stoi(v,&end);if(end!=v.size()||threads<1||threads>64)throw std::invalid_argument("threads");}catch(...){std::cerr<<"invalid thread count\n";return 2;}}
        else {std::cerr<<"unknown or duplicate option\n";return 2;}}
    try {
        if(prefix_count>context || decode_count>context-prefix_count)throw std::invalid_argument("prefill + decode exceeds context");
        const auto metadata=engine::gguf::inspect(argv[1]);std::size_t train_ctx=0;std::string architecture;
        for(const auto& kv:metadata.metadata)if(kv.key=="general.architecture")architecture=std::get<std::string>(kv.typed_value);
        if(architecture.empty())throw std::invalid_argument("missing model architecture");
        for(const auto& kv:metadata.metadata)if(kv.key==architecture+".context_length")train_ctx=std::get<std::uint64_t>(kv.typed_value);
        if(!train_ctx || std::size_t(context)>train_ctx)throw std::invalid_argument("requested context exceeds model training context (no RoPE scaling override)");
        engine::cpu::LlamaModel engine(argv[1],context,max_weight_mib*1024*1024);
        if(integer_q5_attention && !engine.set_integer_q5_attention(true))throw std::runtime_error("integer Q5 attention unavailable");if(integer_iq4_qkv && !engine.set_integer_iq4_qkv(true))throw std::runtime_error("integer IQ4 QKV unavailable");if(integer_iq4_ffn && !engine.set_integer_iq4_ffn(true))throw std::runtime_error("integer IQ4 FFN unavailable");if(integer_head && !engine.set_integer_q8_head(true))throw std::runtime_error("integer head unsupported");engine.set_q4k_scale_cache(q4k_cache);engine.set_packed_head_four(head_four);engine.set_threads(threads);if(!auto_ffn)engine.set_fused_ffn(fused);if(ggml_q8)engine.set_ggml_q8_activations(true);else engine.set_q8_activations(q8);engine.set_fused_qkv(qkv);engine.set_decode_ffn_parallel(decode_ffn);if(packed_head && !engine.set_packed_q8_head(true))throw std::runtime_error("packed head unsupported");
        if(tiled) engine.set_prefill_attention(engine::cpu::PrefillAttention::TiledOnline);
        if(engine.vocab_size()<4) throw std::runtime_error("vocabulary too small");
        // Do not time reference debug logging during graph construction.
        llama_log_set([](ggml_log_level level,const char* text,void*) {if(level==GGML_LOG_LEVEL_WARN || level==GGML_LOG_LEVEL_ERROR)std::cerr<<text;},nullptr);
        llama_backend_init(); auto mp=llama_model_default_params();mp.n_gpu_layers=0;
        auto* m=llama_model_load_from_file(argv[1],mp);if(!m) throw std::runtime_error("llama model load failed");
        if(std::size_t(llama_vocab_n_tokens(llama_model_get_vocab(m)))!=engine.vocab_size())throw std::runtime_error("reference vocabulary size differs");
        auto cp=llama_context_default_params();cp.n_ctx=context;cp.n_batch=context;cp.n_ubatch=context;cp.n_threads=threads;cp.n_threads_batch=threads;cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;
        if(no_flash) cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if(force_flash) cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        auto* ctx=llama_init_from_model(m,cp);if(!ctx) throw std::runtime_error("llama context failed");
        const auto ref_context=llama_n_ctx_seq(ctx);
        if(strict_context && ref_context!=std::uint32_t(context))throw std::runtime_error("reference rounded context; rerun with a matched context capacity");
        if(ref_context!=std::uint32_t(context))std::cerr<<"warning: reference rounded context: requested="<<context<<" actual="<<ref_context<<"; use --strict-context for matched capacity\n";
        std::vector<llama_token> prefix(prefix_count), generated(decode_count);
        for(int i=0;i<prefix_count;++i) prefix[i]=1+((i*97+17)%(engine.vocab_size()-1));
        for(int i=0;i<decode_count;++i) generated[i]=1+((i*131+23)%(engine.vocab_size()-1));
        std::vector<double> ep,ed,lp,ld,etokens,ltokens; double checksum=0;
        auto ms=[](Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();};
        // Two warmup rounds per engine. Alternate run order to reduce order bias.
        for(int r=0;r<rounds+2;++r) for(int j=0;j<2;++j) {
            const bool use_engine=(r+j)%2==0;
            if(use_engine) {
                engine.reset(); auto t0=Clock::now();auto logits=engine.prefill(prefix);auto t1=Clock::now();
                for(auto id:generated) {auto t=Clock::now();logits=engine.decode(id);auto end=Clock::now();if(r>=2)etokens.push_back(ms(t,end));}
                auto t2=Clock::now();checksum+=logits[0];if(r>=2) {ep.push_back(ms(t0,t1));ed.push_back(ms(t1,t2));}
            } else {
                llama_memory_clear(llama_get_memory(ctx),true);auto t0=Clock::now();
                auto b=llama_batch_get_one(prefix.data(),prefix.size());if(llama_decode(ctx,b)!=0) throw std::runtime_error("reference prefill failed");
                auto t1=Clock::now();
                for(auto& id:generated) {auto t=Clock::now();auto d=llama_batch_get_one(&id,1);if(llama_decode(ctx,d)!=0)throw std::runtime_error("reference decode failed");auto end=Clock::now();if(r>=2)ltokens.push_back(ms(t,end));}
                auto t2=Clock::now();checksum+=llama_get_logits_ith(ctx,-1)[0];if(r>=2) {lp.push_back(ms(t0,t1));ld.push_back(ms(t1,t2));}
            }
        }
        auto print=[](const char* name,const char* phase,const std::vector<double>& samples,int tokens) {
            auto sorted=samples;std::sort(sorted.begin(),sorted.end());
            const auto median=paired_stats::median(sorted);
            std::cout<<"engine="<<name<<" phase="<<phase<<" tokens="<<tokens<<" median_ms="<<median<<" tok_s="<<1000*tokens/median<<" samples_ms=";
            for(auto v:samples)std::cout<<v<<',';std::cout<<'\n';
        };
        std::cout<<"threads="<<threads<<" context="<<context<<" weight_limit_mib="<<max_weight_mib<<" reference_context="<<ref_context<<" reference_batch="<<llama_n_batch(ctx)<<" reference_ubatch="<<llama_n_ubatch(ctx)<<" model_train_context="<<train_ctx<<" KV=f32 reference_flash="<<(no_flash?"disabled":force_flash?"enabled":"auto")<<" integer_q5_attention="<<integer_q5_attention<<" integer_iq4_qkv="<<integer_iq4_qkv<<" q4k_cache="<<q4k_cache<<" integer_iq4_ffn="<<integer_iq4_ffn<<" integer_head="<<integer_head<<" head_four="<<head_four<<" packed_head="<<packed_head<<" decode_ffn_parallel="<<decode_ffn<<" fused_qkv="<<qkv<<" ggml_q8="<<ggml_q8<<" q8_activations="<<q8<<" auto_ffn="<<auto_ffn<<" fused_ffn="<<fused<<" prefill_attention="<<(tiled?"tiled-online":"strided")<<" prefix="<<prefix_count<<" decode="<<decode_count<<" rounds="<<rounds<<" warmup=2 checksum="<<checksum<<'\n';
        print("new","prefill",ep,prefix_count);print("llama.cpp","prefill",lp,prefix_count);
        paired_stats::report("prefill_engine_minus_llama",lp,ep,false);
        if(decode_count){print("new","decode",ed,decode_count);print("llama.cpp","decode",ld,decode_count);paired_stats::report("decode_engine_minus_llama",ld,ed,false);}
        if(decode_count){
            auto token_stats=[](const char* name,std::vector<double> samples){std::sort(samples.begin(),samples.end());
                std::cout<<"engine="<<name<<" phase=decode_per_token count="<<samples.size()<<" median_ms="<<paired_stats::median(samples)<<" p95_ms="<<samples[(samples.size()*95+99)/100-1]<<"\n";};
            token_stats("new",etokens);token_stats("llama.cpp",ltokens);
        }
        // Untimed replay observes full logits on identical forced tokens. Different
        // activation arithmetic is expected for quantized models; this is not
        // an independent FP32 oracle or a universal numerical pass/fail gate.
        engine.reset();llama_memory_clear(llama_get_memory(ctx),true);
        auto actual=engine.prefill(prefix);auto b=llama_batch_get_one(prefix.data(),prefix.size());
        if(llama_decode(ctx,b)!=0)throw std::runtime_error("reference replay prefill failed");
        std::size_t mismatches=0,values=0;double max_abs=0,ss=0,ref_ss=0;
        auto compare=[&](){const float* ref=llama_get_logits_ith(ctx,-1);if(!ref)throw std::runtime_error("missing reference logits");
            if(std::max_element(actual.begin(),actual.end())-actual.begin()!=std::max_element(ref,ref+actual.size())-ref)++mismatches;
            for(std::size_t i=0;i<actual.size();++i){if(!std::isfinite(actual[i])||!std::isfinite(ref[i]))throw std::runtime_error("non-finite logits");double d=double(actual[i])-ref[i];max_abs=std::max(max_abs,std::abs(d));ss+=d*d;ref_ss+=double(ref[i])*ref[i];++values;}};
        compare();for(auto& token:generated){actual=engine.decode(token);auto d=llama_batch_get_one(&token,1);if(llama_decode(ctx,d)!=0)throw std::runtime_error("reference replay decode failed");compare();}
        std::cout<<"correctness=observational forced_positions="<<decode_count+1<<" logits="<<values<<" max_abs="<<max_abs<<" rms="<<std::sqrt(ss/values)<<" relative_rms="<<(ref_ss?std::sqrt(ss/ref_ss):0)<<" argmax_mismatches="<<mismatches<<"\n";
        llama_free(ctx);llama_model_free(m);llama_backend_free();
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}

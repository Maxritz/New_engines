// Fixed-width continuous decode benchmark. Includes per-step output logits,
// excludes loading and resets. Reference quantized arithmetic may differ.
#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "llama.h"
#include "paired_stats.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv){try{
    if(argc<3 || (std::string(argv[2])!="--flash" && std::string(argv[2])!="--no-flash")){std::cerr<<"usage: continuous_llama_bench MODEL.gguf --flash|--no-flash [--ggml-q8|--packed-head] [--reference-f32 FILE] [--ticks N] [--rounds N] [--warmup N]\n";return 2;}
    bool packed=false,q8=false,separate=false;std::string reference=argv[1];
    constexpr int sequences=4, threads=2, context=256;int ticks=32,rounds=12,warmup=2;
    for(int i=3;i<argc;++i){const std::string arg=argv[i];if(arg=="--packed-head" && !packed && !q8)packed=true;else if(arg=="--ggml-q8" && !packed && !q8)q8=true;else if(arg=="--reference-f32" && !separate && i+1<argc){reference=argv[++i];separate=true;}else if(arg=="--ticks" && i+1<argc)ticks=std::stoi(argv[++i]);else if(arg=="--rounds" && i+1<argc)rounds=std::stoi(argv[++i]);else if(arg=="--warmup" && i+1<argc)warmup=std::stoi(argv[++i]);else throw std::invalid_argument("invalid benchmark option");}
    if(separate){const auto meta=engine::gguf::inspect(reference);for(const auto& t:meta.tensors)if(t.type!=0)throw std::invalid_argument("reference must contain F32 weights");}
    if(ticks<1 || ticks>context || rounds<1 || rounds>1000 || warmup<0 || warmup>100)throw std::invalid_argument("invalid benchmark dimensions");
    engine::cpu::LlamaModel engine(argv[1],context,512ull<<20);engine.set_threads(threads);if(q8)engine.set_ggml_q8_activations(true);
    const auto pack_start=Clock::now();if(packed && !engine.set_packed_q8_head(true))throw std::runtime_error("packed head unavailable");
    const double pack_ms=std::chrono::duration<double,std::milli>(Clock::now()-pack_start).count();
    for(int i=0;i<sequences;++i)engine.create_sequence(i);
    // Reference graph debug logging can otherwise dominate the timed loop.
    llama_log_set([](ggml_log_level level,const char* text,void*) {if(level==GGML_LOG_LEVEL_WARN || level==GGML_LOG_LEVEL_ERROR)std::cerr<<text;},nullptr);
    llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto* model=llama_model_load_from_file(reference.c_str(),mp);if(!model)throw std::runtime_error("model load");
    auto cp=llama_context_default_params();cp.n_ctx=context*sequences;cp.n_seq_max=sequences;cp.n_batch=sequences;cp.n_ubatch=sequences;cp.n_threads=threads;cp.n_threads_batch=threads;
    cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=std::string(argv[2])=="--flash"?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto* ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("reference context");if(llama_n_ctx_seq(ctx)!=context)throw std::runtime_error("context mismatch");
    std::vector<double> bt,st,rt;double checksum=0;
    for(int r=0;r<rounds+warmup;++r)for(int order=0;order<3;++order){
        const int mode=(r+order)%3;
        if(mode<2)for(int i=0;i<sequences;++i)engine.reset_sequence(i);else llama_memory_clear(llama_get_memory(ctx),true);
        auto start=Clock::now();
        for(int tick=0;tick<ticks;++tick){
            std::vector<engine::cpu::SequenceToken> request;llama_token token[sequences];llama_pos pos[sequences];llama_seq_id seq[sequences],*ptr[sequences];int32_t ns[sequences];int8_t want[sequences];
            for(int i=0;i<sequences;++i){token[i]=1+(tick*131+i*71+17)%(engine.vocab_size()-1);request.push_back({std::uint64_t(i),token[i]});pos[i]=tick;seq[i]=i;ptr[i]=&seq[i];ns[i]=1;want[i]=1;}
            if(mode==0){auto logits=engine.decode_sequences(request);checksum+=logits.back()[0];}
            else if(mode==1){for(const auto& req:request){auto logits=engine.decode_sequences({req});checksum+=logits[0][0];}}
            else {llama_batch b{};b.n_tokens=sequences;b.token=token;b.pos=pos;b.n_seq_id=ns;b.seq_id=ptr;b.logits=want;if(llama_decode(ctx,b))throw std::runtime_error("reference decode");checksum+=llama_get_logits_ith(ctx,-1)[0];}
        }
        auto end=Clock::now();if(r>=warmup){double ms=std::chrono::duration<double,std::milli>(end-start).count();(mode==0?bt:mode==1?st:rt).push_back(ms);}
    }
    auto print=[](const char* name,const std::vector<double>& x){auto a=x;std::sort(a.begin(),a.end());std::cout<<name<<" median_ms="<<paired_stats::median(a)<<" samples_ms=";for(auto v:x)std::cout<<v<<',';std::cout<<'\n';};
    std::cout<<"streams="<<sequences<<" ticks="<<ticks<<" tokens="<<sequences*ticks<<" context_per_sequence="<<context<<" reference_context_per_sequence="<<llama_n_ctx_seq(ctx)<<" threads="<<threads<<" flash="<<argv[2]<<" activation="<<(q8?"experimental-partial-ggml-q8":"FP32")<<" reference_weights="<<(separate?"separate-f32":"original-quantized")<<" packed_head_bytes="<<engine.packed_q8_head_bytes()<<" pack_setup_ms="<<pack_ms<<" kv=F32 rounds="<<rounds<<" warmup="<<warmup<<" checksum="<<checksum<<'\n';
    print("engine_batched",bt);print("engine_serial",st);print("llama_batched",rt);
    llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;
}catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}}

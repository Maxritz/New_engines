// Interleaved multi-sequence logits against pinned llama.cpp F32 oracle.
// The oracle file must be independently dequantized by ggml; timing is not measured.
#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char** argv) {
 try {
    if(argc<3 || argc>6) {std::cerr<<"usage: continuous_llama_compare ENGINE.gguf F32_ORACLE.gguf [--packed-head] [--threads N]\n";return 2;}
    bool packed=false;int threads=2;for(int i=3;i<argc;++i){const std::string flag=argv[i];if(flag=="--packed-head" && !packed)packed=true;else if(flag=="--threads" && i+1<argc){threads=std::stoi(argv[++i]);if(threads<1 || threads>16)throw std::invalid_argument("invalid threads");}else throw std::invalid_argument("invalid argument");}
    auto meta=engine::gguf::inspect(argv[2]);for(const auto& t:meta.tensors)if(t.type!=0)throw std::runtime_error("oracle must be F32");
    engine::cpu::LlamaModel engine(argv[1],256,512ull<<20);
    engine.set_threads(threads);if(packed && !engine.set_packed_q8_head(true))throw std::runtime_error("packed head unavailable");
    llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;
    auto* model=llama_model_load_from_file(argv[2],mp);if(!model)throw std::runtime_error("reference load");
    auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_seq_max=8;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=threads;cp.n_threads_batch=threads;
    cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto* ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("reference context");
    if(llama_n_ctx_seq(ctx)!=256)throw std::runtime_error("reference context mismatch");
    engine.create_sequence(0);engine.create_sequence(1);
    std::size_t values=0,failures=0,steps=0;double maxerr=0;
    for(int step=0;step<20;++step){
        if(step==1)for(int id=2;id<8;++id)engine.create_sequence(id);
        if(step==6){engine.remove_sequence(1);if(!llama_memory_seq_rm(llama_get_memory(ctx),1,-1,-1))throw std::runtime_error("reference removal");}
        if(step==8)engine.create_sequence(1);
        std::vector<int> ids;
        if(step%3!=1)ids.push_back(0);
        if(step<6 || step>=8)ids.push_back(1);
        if(step>=1)for(int id=2;id<8;++id)if(step%4!=1 || id%2==0)ids.push_back(id);
        if(step%2)std::reverse(ids.begin(),ids.end());
        std::vector<engine::cpu::SequenceToken> request;
        std::vector<llama_token> token(ids.size());std::vector<llama_pos> pos(ids.size());
        std::vector<int32_t> ns(ids.size(),1);std::vector<llama_seq_id> seq(ids.begin(),ids.end());
        std::vector<llama_seq_id*> ptr(ids.size());std::vector<int8_t> want(ids.size(),1);
        for(std::size_t i=0;i<ids.size();++i){
            token[i]=1+(step*131+ids[i]*71+17)%(engine.vocab_size()-1);
            pos[i]=engine.sequence_position(ids[i]);ptr[i]=&seq[i];request.push_back({std::uint64_t(ids[i]),token[i]});
        }
        auto got=engine.decode_sequences(request);
        llama_batch b{};b.n_tokens=int32_t(ids.size());b.token=token.data();b.pos=pos.data();b.n_seq_id=ns.data();b.seq_id=ptr.data();b.logits=want.data();
        if(llama_decode(ctx,b))throw std::runtime_error("reference decode failed");
        for(std::size_t i=0;i<ids.size();++i){const auto* ref=llama_get_logits_ith(ctx,int(i));if(!ref)throw std::runtime_error("missing logits");
            for(std::size_t j=0;j<got[i].size();++j){const double x=got[i][j],y=ref[j],d=std::abs(x-y);if(!std::isfinite(x)||!std::isfinite(y)||d>0.0005+0.0002*std::abs(y))++failures;maxerr=std::max(maxerr,d);++values;}
        }
        ++steps;
    }
    std::cout<<"steps="<<steps<<" logit_values="<<values<<" max_abs="<<maxerr<<" failures="<<failures<<" threads="<<threads<<" packed_head="<<packed<<" atol=0.0005 rtol=0.0002 reference=F32 flash=off kv=F32\n";
    llama_free(ctx);llama_model_free(model);llama_backend_free();return failures?1:0;
 }catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<'\n';return 2;}
}

// Optional independent llama.cpp F32 model comparison: prefill and follow-on decode.
#include "engine/llama_model.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char** argv) {
    if(argc!=2 && argc!=3){std::cerr<<"usage: prefill_llama_compare ENGINE_MODEL.gguf [REFERENCE_F32.gguf]\n";return 2;}
    try {
        engine::cpu::LlamaModel ours(argv[1],64,512ull*1024*1024);
        llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=0;
        auto* model=llama_model_load_from_file(argc==3?argv[2]:argv[1],mp);if(!model)throw std::runtime_error("reference load failed");
        auto cp=llama_context_default_params();cp.n_ctx=64;cp.n_batch=64;cp.n_ubatch=64;cp.n_threads=1;cp.n_threads_batch=1;
        cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        auto* ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("reference context failed");
        auto compare=[&](const std::vector<float>& a){const float* b=llama_get_logits_ith(ctx,-1);if(!b)throw std::runtime_error("missing reference logits");double max=0;
            for(std::size_t i=0;i<a.size();++i){if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("non-finite logits");max=std::max(max,double(std::abs(a[i]-b[i])));}
            std::cout<<" max_abs="<<max<<'\n';if(max>0.02)throw std::runtime_error("logit tolerance failed");};
        auto feed=[&](std::vector<llama_token>& ids){auto batch=llama_batch_get_one(ids.data(),ids.size());if(llama_decode(ctx,batch))throw std::runtime_error("reference decode failed");};
        for(int threads:{1,2}) for(bool fused:{false,true}) for(auto mode:{engine::cpu::PrefillAttention::Strided,engine::cpu::PrefillAttention::TiledOnline}) for(int prefix:{0,3}) for(int n:{2,3,7,33,60}) {
            if(prefix+n+1>64)continue;ours.reset();if(ours.threads()!=std::size_t(threads))ours.set_threads(threads);ours.set_fused_ffn(fused);ours.set_prefill_attention(mode);llama_memory_clear(llama_get_memory(ctx),true);
            for(int i=0;i<prefix;++i){std::vector<llama_token> id{1+i};ours.decode(id[0]);feed(id);}
            std::vector<llama_token> ids(n);for(int i=0;i<n;++i)ids[i]=1+((i*97+17)%(ours.vocab_size()-1));
            auto logits=ours.prefill(ids);feed(ids);std::cout<<"threads="<<threads<<" fused="<<fused<<" mode="<<(mode==engine::cpu::PrefillAttention::Strided?"strided":"tiled")<<" prefix="<<prefix<<" count="<<n;compare(logits);
            std::vector<llama_token> next{42};logits=ours.decode(next[0]);feed(next);std::cout<<"subsequent_decode";compare(logits);
        }
        llama_free(ctx);llama_model_free(model);llama_backend_free();
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

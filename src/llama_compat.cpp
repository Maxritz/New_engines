#include "engine/llama_compat.h"
#include <algorithm>
#include <llama.h>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace engine {
namespace {
struct ModelDeleter { void operator()(llama_model* p) const {if(p)llama_model_free(p);} };
struct ContextDeleter { void operator()(llama_context* p) const {if(p)llama_free(p);} };
struct BatchDeleter { void operator()(llama_batch_ext* p) const {if(p)llama_batch_ext_free(p);} };
}
struct LlamaCompat::Impl {
    std::unique_ptr<llama_model,ModelDeleter> model;
    std::unique_ptr<llama_context,ContextDeleter> ctx;
    std::size_t capacity=0,batch_size=0,vocab=0,pos=0;
    bool poisoned=false;
    Impl(const std::string& path,const LlamaCompatOptions& o){
        if(path.empty() || !o.context || !o.batch || o.threads<1 || o.gpu_layers<0 ||
           o.context>std::uint32_t(std::numeric_limits<std::int32_t>::max()) || o.batch>o.context)
            throw std::invalid_argument("invalid llama compatibility options");
        static std::once_flag init;std::call_once(init,[]{llama_backend_init();});
        if(o.gpu_layers && !llama_supports_gpu_offload())throw std::runtime_error("llama.cpp backend has no GPU offload");
        auto mp=llama_model_default_params();mp.n_gpu_layers=o.gpu_layers;
        model.reset(llama_model_load_from_file(path.c_str(),mp));
        if(!model)throw std::runtime_error("llama.cpp could not load model");
        const auto nv=llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        if(nv<=0)throw std::runtime_error("invalid model vocabulary");vocab=std::size_t(nv);
        auto cp=llama_context_default_params();cp.n_ctx=o.context;cp.n_batch=o.batch;cp.n_ubatch=o.batch;
        cp.n_seq_max=1;cp.n_threads=o.threads;cp.n_threads_batch=o.threads;
        cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;
        cp.flash_attn_type=o.flash_attention?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx.reset(llama_init_from_model(model.get(),cp));
        if(!ctx || !llama_get_memory(ctx.get()))throw std::runtime_error("llama.cpp could not create generative context");
        if(llama_n_ctx_seq(ctx.get())<o.context || llama_n_batch(ctx.get())<o.batch)
            throw std::runtime_error("llama.cpp returned smaller context or batch capacity");
        capacity=o.context;batch_size=o.batch;
    }
    std::vector<float> run(const std::vector<std::int32_t>& tokens){
        if(poisoned)throw std::logic_error("compatibility context requires reset after inference failure");
        if(tokens.empty() || tokens.size()>batch_size || tokens.size()>capacity-pos)
            throw std::invalid_argument("invalid token batch or context exceeded");
        for(auto token:tokens)if(token<0 || std::size_t(token)>=vocab)throw std::invalid_argument("token outside vocabulary");
        std::vector<float> result(vocab); // Allocate before llama_process changes state.
        std::unique_ptr<llama_batch_ext,BatchDeleter> batch(llama_batch_ext_init(ctx.get()));
        if(!batch)throw std::runtime_error("llama.cpp batch allocation failed");
        for(std::size_t i=0;i<tokens.size();++i){
            int idx=llama_batch_ext_add_token(batch.get(),0,tokens[i]);llama_pos p=llama_pos(pos+i);
            if(idx<0 || !llama_batch_ext_set_pos(batch.get(),idx,&p) ||
               !llama_batch_ext_set_output_logits(batch.get(),idx,i+1==tokens.size()))
                throw std::runtime_error("llama.cpp rejected token batch");
        }
        // A failed process may have committed some hybrid recurrent state. Do
        // not attempt partial rollback: require an explicit full reset.
        if(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())!=0){poisoned=true;throw std::runtime_error("llama.cpp inference failed; reset required");}
        const auto* logits=llama_get_logits_ith(ctx.get(),-1);
        if(!logits){poisoned=true;throw std::runtime_error("llama.cpp returned no logits; reset required");}
        std::copy_n(logits,vocab,result.data());pos+=tokens.size();return result;
    }
};
LlamaCompat::LlamaCompat(const std::string& path,LlamaCompatOptions options):impl_(std::make_unique<Impl>(path,options)){}
LlamaCompat::~LlamaCompat()=default;
std::size_t LlamaCompat::vocab_size()const{return impl_->vocab;}
std::size_t LlamaCompat::position()const{return impl_->pos;}
std::vector<float> LlamaCompat::decode(std::int32_t token){return impl_->run({token});}
std::vector<float> LlamaCompat::prefill(const std::vector<std::int32_t>& tokens){return impl_->run(tokens);}
void LlamaCompat::reset(){llama_memory_clear(llama_get_memory(impl_->ctx.get()),true);impl_->pos=0;impl_->poisoned=false;}
}

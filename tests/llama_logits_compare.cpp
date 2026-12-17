// Optional end-to-end logit check against a locally built llama.cpp.
#include "engine/llama_model.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
int main(int argc,char** argv) {
    if(argc<2 || argc>4 || (argc==4 && std::string(argv[3])!="--no-flash")) { std::cerr<<"usage: llama_logits_compare model.gguf [max_abs_tolerance [--no-flash]]\n"; return 2; }
    try {
        const double tolerance=argc>=3?std::stod(argv[2]):0.02;
        if(!std::isfinite(tolerance) || tolerance<=0) throw std::invalid_argument("invalid tolerance");
        engine::cpu::LlamaModel ours(argv[1],64,512ULL*1024*1024);
        llama_backend_init(); auto mp=llama_model_default_params(); mp.n_gpu_layers=0;
        auto* model=llama_model_load_from_file(argv[1],mp); if(!model) return 2;
        auto cp=llama_context_default_params(); cp.n_ctx=64; cp.n_batch=64; cp.n_ubatch=64;
        if(argc==4) cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        std::cout<<"reference_flash="<<(argc==4?"disabled":"auto")<<" kv=f32\n";
        cp.n_threads=1; cp.n_threads_batch=1; cp.type_k=GGML_TYPE_F32; cp.type_v=GGML_TYPE_F32;
        auto* ctx=llama_init_from_model(model,cp); if(!ctx) return 2;
        std::vector<llama_token> tokens={1,15043,3186,29991,13};
        for(auto token:tokens) {
            auto actual=ours.decode(token);
            auto batch=llama_batch_get_one(&token,1);
            if(llama_decode(ctx,batch)!=0) throw std::runtime_error("llama_decode failed");
            const float* ref=llama_get_logits_ith(ctx,-1);
            double max_diff=0,mean=0; std::size_t at=0;
            for(std::size_t i=0;i<actual.size();++i) { double diff=std::abs(actual[i]-ref[i]); mean+=diff; if(diff>max_diff) { max_diff=diff; at=i; } }
            auto best=std::max_element(actual.begin(),actual.end())-actual.begin();
            auto reference=std::max_element(ref,ref+actual.size())-ref;
            std::cout << "position="<<ours.position()<<" max_abs="<<max_diff<<" mean_abs="<<mean/actual.size()<<" index="<<at<<" argmax="<<best<<" ref_argmax="<<reference<<"\n";
            if(max_diff>tolerance || best!=reference) throw std::runtime_error("logit parity failed");
        }
        ours.reset(); auto pref=ours.prefill({1,15043,3186}); ours.reset();
        (void)ours.decode(1); (void)ours.decode(15043); auto seq=ours.decode(3186);
        for(std::size_t i=0;i<seq.size();++i) if(std::abs(pref[i]-seq[i])>1e-6) throw std::runtime_error("prefill/decode mismatch");
        llama_free(ctx); llama_model_free(model); llama_backend_free();
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

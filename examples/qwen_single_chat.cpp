// Minimal greedy single-turn Qwen ChatML example. Not a general chat client.
//
// Wired (2026-12-24):
//  - Memory preflight: LlamaModel's constructor runs the conservative
//    fail-closed check before the file is read (docs/MEMORY_PREFLIGHT.md).
//    A refusal throws engine::cpu::PreflightRefused; this consumer prints the
//    message and exits with code 4 (the documented preflight refusal code).
//  - Hardware-aware auto-tuning (docs/TUNING_WIRING.md): the final effective
//    configuration (threads, pin order, cache budget, sources) is printed
//    once at startup from CLI > env > config > probe resolution, and the
//    resolved thread count is applied to the model before loading.
#include "engine/llama_cpp_tokenizer.h"
#include "engine/llama_model.h"
#include "engine/memory_preflight.h"
#include "engine/tuning.h"
#include "llama.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
int main(int argc,char** argv) {
    if(argc!=5){std::cerr<<"usage: qwen_single_chat MODEL.gguf CONTEXT MAX_NEW_TOKENS USER_TEXT\n";return 2;}
    try {
        const auto context=std::stoul(argv[2]),max_new=std::stoul(argv[3]);
        if(context==0 || max_new==0 || max_new>context)throw std::invalid_argument("invalid context or generation limit");
        llama_backend_init();
        // Hardware-aware auto-tuning (§1): report final effective configuration
        // at startup. Env-driven; the measured sweep is opt-in via NEW_ENGINE_SWEEP=1.
        engine::cpu::AutoTuneRequest tune_req{std::nullopt,std::nullopt,std::getenv("NEW_ENGINE_TUNING_PROFILE"),std::getenv("NEW_ENGINE_SWEEP")!=nullptr,true};
        auto tune=engine::cpu::auto_tune_threads(tune_req);
        std::cerr<<"[tuning] "<<tune.report<<'\n';
        if(!tune.notice.empty())std::cerr<<"[tuning] NOTICE: "<<tune.notice<<'\n';
        {
            engine::LlamaCppTokenizer tokenizer(argv[1]);
            auto prompt=tokenizer.qwen_single_user_prompt(argv[4]);
            if(prompt.empty() || prompt.size()>context || max_new>context-prompt.size())throw std::invalid_argument("prompt plus generation limit exceeds context");
            engine::cpu::LlamaModel model(argv[1],context,1ull<<30);
            if(model.vocab_size()!=tokenizer.vocab_size())throw std::runtime_error("vocabulary size mismatch");
            if(tune.resolution.decode_threads>0)model.set_threads(tune.resolution.decode_threads);
            auto logits=model.prefill(prompt);std::vector<std::int32_t> generated;
            for(std::size_t i=0;i<max_new;++i){
                const auto token=static_cast<std::int32_t>(std::max_element(logits.begin(),logits.end())-logits.begin());
                if(tokenizer.is_end_of_generation(token))break;
                generated.push_back(token);
                if(i+1<max_new)logits=model.decode(token);
            }
            std::cout<<tokenizer.decode(generated,false,false)<<'\n';
        }
        llama_backend_free();
    } catch(const engine::cpu::PreflightRefused& e){std::cerr<<"preflight refused: "<<e.what()<<'\n';return 4;}
    catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}
}

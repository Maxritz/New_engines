// Small deterministic greedy smoke test, not a language-quality benchmark.
#include "engine/llama_model.h"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
int main(int argc,char**argv) {
    if(argc!=2){std::cerr<<"usage: activation_policy_probe MODEL.gguf\n";return 2;}
    try {
        engine::cpu::LlamaModel m(argv[1],64,512ull*1024*1024);
        const std::vector<std::vector<std::int32_t>> prompts={{1,15043,3186,29991},{1,15043,13},{1,13,450,29991},{1,3186,13}};
        for(std::size_t p=0;p<prompts.size();++p){m.reset();auto logits=m.prefill(prompts[p]);std::cout<<"prompt="<<p<<" tokens=";
            for(int i=0;i<12;++i){auto tok=std::int32_t(std::max_element(logits.begin(),logits.end())-logits.begin());std::cout<<tok<<(i==11?'\n':',');if(i<11)logits=m.decode(tok);}}
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

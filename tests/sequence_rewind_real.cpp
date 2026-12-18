#include "engine/llama_model.h"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc,char** argv) {
    if(argc!=2){std::cerr<<"usage: sequence_rewind_real MODEL.gguf\n";return 2;}
    try {
        engine::cpu::LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);
        if(!m.set_packed_q8_head(true))throw std::runtime_error("packed head unavailable");
        for(int i=0;i<8;++i)m.create_sequence(i);
        // 0..3 accumulate a suffix and rewind; 4..7 retain only the prefix.
        for(int t=0;t<8;++t) {
            std::vector<engine::cpu::SequenceToken> req;
            for(int s=0;s<(t<4?8:4);++s)req.push_back({std::uint64_t(s),std::int32_t(1+(t*131+(s%4)*71+17)%(m.vocab_size()-1))});
            m.decode_sequences(req);
        }
        for(int s=0;s<4;++s)m.rewind_sequence(s,4);
        double max_error=0;std::size_t checked=0;
        for(int t=4;t<12;++t) {
            std::vector<engine::cpu::SequenceToken> req;
            for(int s=0;s<8;++s)req.push_back({std::uint64_t(s),std::int32_t(1+(t*199+(s%4)*23+7)%(m.vocab_size()-1))});
            auto logits=m.decode_sequences(req);
            for(int s=0;s<4;++s)for(std::size_t j=0;j<logits[s].size();++j){
                double error=std::abs(double(logits[s][j])-logits[s+4][j]);max_error=std::max(max_error,error);++checked;
                if(!std::isfinite(error) || error>1e-5)throw std::runtime_error("replayed logits mismatch");
            }
        }
        std::cout<<"checked_logits="<<checked<<" max_abs_error="<<max_error<<"\n";
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

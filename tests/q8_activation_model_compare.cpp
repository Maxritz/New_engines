// Small deterministic precision/quality smoke test; not a representative corpus.
#include "engine/llama_model.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
static double nll(const std::vector<float>& x,std::int32_t target){
    auto m=*std::max_element(x.begin(),x.end());double sum=0;for(float v:x)sum+=std::exp(double(v)-m);
    return double(m)+std::log(sum)-x.at(target);
}
int main(int argc,char**argv){
    if(argc!=2){std::cerr<<"usage: q8_activation_model_compare MODEL.gguf\n";return 2;}
    try{
        engine::cpu::LlamaModel fp(argv[1],64,512ull*1024*1024),q8(argv[1],64,512ull*1024*1024);
        q8.set_threads(2);q8.set_fused_ffn(true);q8.set_q8_activations(true);
        const std::vector<std::vector<std::int32_t>> prompts={{1,15043,3186,29991,13,450,29991,13},{1,15043,13,6716,2462,29892,263,2217},
            {1,13,450,29991,319,2217,7826,471},{1,3186,13,6716,2462,29892,263,2217}};
        double maxdiff=0,mean=0,nll_fp=0,nll_q8=0;std::size_t count=0,top1=0,values=0;
        for(const auto& seq:prompts){fp.reset();q8.reset();for(std::size_t i=0;i+1<seq.size();++i){auto a=fp.decode(seq[i]),b=q8.decode(seq[i]);
            nll_fp+=nll(a,seq[i+1]);nll_q8+=nll(b,seq[i+1]);++count;
            top1+=std::max_element(a.begin(),a.end())-a.begin()==std::max_element(b.begin(),b.end())-b.begin();
            for(std::size_t j=0;j<a.size();++j){double d=std::abs(double(a[j])-b[j]);maxdiff=std::max(maxdiff,d);mean+=d;++values;}
        }}
        std::cout<<"teacher_forced positions="<<count<<" top1_match="<<top1<<" max_abs="<<maxdiff<<" mean_abs="<<mean/values
                 <<" nll_fp="<<nll_fp/count<<" nll_q8="<<nll_q8/count<<" nll_delta="<<(nll_q8-nll_fp)/count<<'\n';
        for(std::size_t p=0;p<prompts.size();++p){fp.reset();q8.reset();std::vector<std::int32_t> prefix(prompts[p].begin(),prompts[p].begin()+4);
            auto a=fp.prefill(prefix),b=q8.prefill(prefix);std::size_t match=0;std::vector<int> va,vb;
            for(int j=0;j<12;++j){int ta=std::max_element(a.begin(),a.end())-a.begin(),tb=std::max_element(b.begin(),b.end())-b.begin();match+=ta==tb;va.push_back(ta);vb.push_back(tb);if(j<11){a=fp.decode(ta);b=q8.decode(tb);}}
            std::cout<<"greedy prompt="<<p<<" match="<<match<<"/12 fp=";for(int v:va)std::cout<<v<<',';std::cout<<" q8=";for(int v:vb)std::cout<<v<<',';std::cout<<'\n';
        }
        for(int threads:{1,2})for(bool fused:{false,true})for(int online:{0,1})for(std::size_t len:{std::size_t(3),std::size_t(8),std::size_t(17),std::size_t(33)}) {
            engine::cpu::LlamaModel bmodel(argv[1],64,512ull*1024*1024),smodel(argv[1],64,512ull*1024*1024);
            bmodel.set_threads(threads);bmodel.set_fused_ffn(fused);bmodel.set_fused_qkv(true);bmodel.set_q8_activations(true);if(online)bmodel.set_prefill_attention(engine::cpu::PrefillAttention::TiledOnline);smodel.set_q8_activations(true);
            std::vector<std::int32_t> ids(len);for(std::size_t i=0;i<len;++i)ids[i]=1+((i*97+17)%(bmodel.vocab_size()-1));
            auto a=bmodel.prefill(ids);std::vector<float>b;for(auto id:ids)b=smodel.decode(id);double e=0;
            for(std::size_t i=0;i<a.size();++i)e=std::max(e,std::abs(double(a[i])-b[i]));
            std::cout<<"q8_batch threads="<<threads<<" fused="<<fused<<" online="<<online<<" len="<<len<<" max_abs="<<e<<'\n';
            if(e>1e-4)throw std::runtime_error("Q8 batch mismatch");
        }
        engine::cpu::LlamaModel batch(argv[1],64,512ull*1024*1024),seq(argv[1],64,512ull*1024*1024);batch.set_threads(2);batch.set_fused_ffn(true);batch.set_q8_activations(true);seq.set_q8_activations(true);
        std::vector<std::int32_t> ids(33);for(std::size_t i=0;i<ids.size();++i)ids[i]=1+((i*97+17)%(batch.vocab_size()-1));
        auto a=batch.prefill(ids);std::vector<float>b;for(auto id:ids)b=seq.decode(id);double e=0;for(std::size_t i=0;i<a.size();++i)e=std::max(e,std::abs(double(a[i])-b[i]));
        std::cout<<"q8_batch_vs_decode max_abs="<<e<<'\n';if(e>1e-4)throw std::runtime_error("Q8 batch mismatch");
        bool rejected=false;try{batch.set_q8_activations(false);}catch(const std::logic_error&){rejected=true;}if(!rejected)throw std::runtime_error("mode changed with live cache");
        batch.reset();batch.set_q8_activations(false);if(batch.decode(ids[0]).size()!=batch.vocab_size())return 1;
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}

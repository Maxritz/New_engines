// Complete, multi-step speculative generation versus target-only decoding.
// Model load and the common one-token prefix are outside timed regions.
#include "engine/parallel_speculative.h"
#include "engine/gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;using Clock=std::chrono::steady_clock;
static int sample(const std::vector<float>& z,std::mt19937_64& rng){float m=finite_max_logits(z.data(),z.size());std::vector<double> p(z.size());double sum=0;for(std::size_t i=0;i<z.size();++i){p[i]=std::exp(double(z[i])-m);sum+=p[i];}double threshold=std::uniform_real_distribution<double>(0.,1.)(rng)*sum,c=0;for(std::size_t i=0;i<p.size();++i){c+=p[i];if(threshold<c)return int(i);}return int(p.size()-1);}
int main(int argc,char**argv){try{
 if(argc!=3)throw std::invalid_argument("usage: parallel_generation_bench TARGET DRAFT");
 auto tok=[](const char*p){return engine::gguf::read_string_array(p,"tokenizer.ggml.tokens",1000000,256ull<<20);};
 if(tok(argv[1])!=tok(argv[2])||engine::gguf::read_float_array(argv[1],"tokenizer.ggml.scores",1000000)!=engine::gguf::read_float_array(argv[2],"tokenizer.ggml.scores",1000000)||engine::gguf::read_int32_array(argv[1],"tokenizer.ggml.token_type",1000000)!=engine::gguf::read_int32_array(argv[2],"tokenizer.ggml.token_type",1000000))throw std::runtime_error("incompatible tokenizers");
 LlamaModel target(argv[1],32,512ull<<20),draft(argv[2],32,512ull<<20);target.set_threads(2);draft.set_threads(2);ThreadPool pool(2);constexpr int rounds=6,trials=12,budget=16,depth=3;
 for(int r=0;r<rounds;++r){double elapsed[3]={};std::size_t accepted[3]={},steps[3]={},checksum[3]={};
  for(int trial=0;trial<trials;++trial){std::vector<std::int32_t> reference[2];std::vector<float> target_log[2],draft_log[2];std::mt19937_64 endrng[2];std::size_t count[2]={};
   for(int j=0;j<3;++j){int mode=(r+trial+j)%3;target.reset();draft.reset();auto p=target.prefill({23}),q=draft.prefill({23});std::mt19937_64 rng(523000+r*trials+trial);std::vector<std::int32_t> out;std::size_t acc=0,step=0;auto start=Clock::now();
    if(mode==2){auto result=speculative_generate_parallel(target,draft,p,q,budget,depth,{},rng,pool);out=std::move(result.tokens);acc=result.accepted;step=result.steps;}
    else while(out.size()<budget){if(mode==0){auto t=sample(p,rng);out.push_back(t);p=target.decode(t);}else{std::size_t k=std::min<std::size_t>(depth,budget-out.size()-1);auto result=speculative_depth_step(target,draft,p,q,k,{},rng);out.insert(out.end(),result.tokens.begin(),result.tokens.end());acc+=result.accepted;++step;}}
    elapsed[mode]+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();accepted[mode]+=acc;steps[mode]+=step;for(auto t:out)checksum[mode]+=t+1;
    if(mode){const auto ix=mode-1;reference[ix]=std::move(out);target_log[ix]=std::move(p);draft_log[ix]=std::move(q);endrng[ix]=rng;count[ix]=acc;}
   }
   if(reference[0]!=reference[1]||target_log[0]!=target_log[1]||draft_log[0]!=draft_log[1]||endrng[0]!=endrng[1]||count[0]!=count[1])throw std::runtime_error("serial/parallel generation mismatch");
  }
  if(r)for(int mode=0;mode<3;++mode)std::cout<<"round="<<r<<" mode="<<(mode==0?"target_only":mode==1?"serial_spec":"parallel_spec")<<" trials="<<trials<<" tokens="<<trials*budget<<" accepted="<<accepted[mode]<<" steps="<<steps[mode]<<" total_ms="<<elapsed[mode]<<" ms_per_token="<<elapsed[mode]/(trials*budget)<<" checksum="<<checksum[mode]<<'\n';
 }
 std::cout<<"paired_serial_parallel_histories_logits_rng=PASS\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

// Paired real-target/real-draft verifier benchmark. This is not a full
// generation loop: common prefix, preparation and drafting are reported apart.
#include "engine/parallel_speculative.h"
#include "engine/gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
static std::vector<double> probabilities(const std::vector<float>& x){double sum=0;float m=finite_max_logits(x.data(),x.size());std::vector<double> p(x.size());for(std::size_t i=0;i<x.size();++i){p[i]=std::exp(double(x[i])-m);sum+=p[i];}for(auto&v:p)v/=sum;return p;}
static int draw(const std::vector<double>& p,double u){double sum=0;for(double v:p)sum+=v;double t=u*sum,c=0;int last=-1;for(std::size_t i=0;i<p.size();++i)if(p[i]>0){last=int(i);c+=p[i];if(t<c)return last;}if(last<0)throw std::runtime_error("empty proposal");return last;}
int main(int argc,char**argv){try{
 if(argc!=3)throw std::invalid_argument("usage: real_parallel_verifier_bench TARGET DRAFT");
 auto tok=[](const char*p){return engine::gguf::read_string_array(p,"tokenizer.ggml.tokens",1000000,256ull<<20);};
 if(tok(argv[1])!=tok(argv[2]) || engine::gguf::read_float_array(argv[1],"tokenizer.ggml.scores",1000000)!=engine::gguf::read_float_array(argv[2],"tokenizer.ggml.scores",1000000) || engine::gguf::read_int32_array(argv[1],"tokenizer.ggml.token_type",1000000)!=engine::gguf::read_int32_array(argv[2],"tokenizer.ggml.token_type",1000000))throw std::runtime_error("incompatible tokenizers");
 LlamaModel target(argv[1],32,512ull<<20),draft_model(argv[2],32,512ull<<20);target.set_threads(2);draft_model.set_threads(2);ThreadPool pool(2);std::mt19937_64 rng(650123);std::uniform_real_distribution<double> uniform(0.,1.);
 constexpr int rounds=6,trials=30,k=4;std::size_t mismatches=0,accepted=0,rejections=0,bonuses=0,checksum=0;
 for(int r=0;r<rounds;++r){double draft_ms=0,prep_ms=0,serial_ms=0,parallel_ms=0;std::size_t ra=0,rr=0;
  for(int trial=0;trial<trials;++trial){
   target.reset();draft_model.reset();auto prefix=target.prefill({23});auto qlog=draft_model.prefill({23});std::vector<std::int32_t> proposed;std::vector<std::vector<double>> q;std::vector<double> u;
   auto begin=Clock::now();for(int i=0;i<k;++i){q.push_back(probabilities(qlog));proposed.push_back(draw(q.back(),uniform(rng)));u.push_back(uniform(rng));qlog=draft_model.decode(proposed.back());}draft_ms+=ms(begin);double final_u=uniform(rng);
   begin=Clock::now();std::vector<PreparedProposal> ready;for(const auto& p:q)ready.emplace_back(p);prep_ms+=ms(begin);
   SampledVerification results[2];std::size_t positions[2];std::vector<float> keys[2],values[2],committed_logits[2];
   for(int j=0;j<2;++j){int mode=(r+trial+j)%2;target.reset();auto p=target.prefill({23});begin=Clock::now();if(mode==0)results[mode]=verify_sampled_draft_batched(target,proposed,p,q,u,final_u);else results[mode]=verify_sampled_draft_parallel(target,proposed,p,ready,u,final_u,pool);double elapsed=ms(begin);if(mode==0)serial_ms+=elapsed;else parallel_ms+=elapsed;positions[mode]=target.position();target.copy_kv_cache(0,keys[mode],values[mode]);committed_logits[mode]=target.decode(results[mode].next_token);}
   if(results[0].accepted!=results[1].accepted || results[0].next_token!=results[1].next_token || results[0].next_logits!=results[1].next_logits || positions[0]!=positions[1] || positions[0]!=1+results[0].accepted || keys[0]!=keys[1] || values[0]!=values[1] || committed_logits[0]!=committed_logits[1]){++mismatches;throw std::runtime_error("paired verifier mismatch");}
   ra+=results[0].accepted;rr+=results[0].accepted<k;checksum+=results[0].next_token+1;
  }
  if(r){accepted+=ra;rejections+=rr;bonuses+=trials-rr;std::cout<<"round="<<r<<" trials="<<trials<<" k="<<k<<" accepted="<<ra<<" rejections="<<rr<<" bonuses="<<(trials-rr)<<" draft_ms="<<draft_ms<<" prepare_ms="<<prep_ms<<" serial_ms="<<serial_ms<<" parallel_cached_ms="<<parallel_ms<<" parallel_with_prepare_ms="<<parallel_ms+prep_ms<<'\n';}
 }
 std::cout<<"measured_trials="<<(rounds-1)*trials<<" accepted="<<accepted<<" rejections="<<rejections<<" bonuses="<<bonuses<<" mismatches="<<mismatches<<" layer0_kv_and_correction_replay=PASS checksum_including_warmup="<<checksum<<'\n';
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

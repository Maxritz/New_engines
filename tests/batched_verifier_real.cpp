// Real-model verification checks, including every rejection position and KV.
#include "engine/speculative.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
static int argmax(const std::vector<float>& x){return int(std::max_element(x.begin(),x.end())-x.begin());}
int main(int argc,char**argv){try{
 if(argc!=2)throw std::invalid_argument("usage: batched_verifier_real MODEL.gguf");
 LlamaModel m(argv[1],64,512ull<<20),ref(argv[1],64,512ull<<20);m.set_threads(2);ref.set_threads(2);
 auto seed=ref.decode(23),cur=seed;std::vector<std::int32_t> proposal;for(int t=0;t<4;++t){auto id=argmax(cur);proposal.push_back(id);cur=ref.decode(id);}
 double maxlog=0,maxkv=0;std::size_t values=0;
 for(auto mode:{PrefillAttention::Strided,PrefillAttention::TiledOnline})for(int cutoff=0;cutoff<=4;++cutoff){
  m.reset();ref.reset();m.set_prefill_attention(mode);auto a=m.decode(23);auto b=ref.decode(23);auto draft=proposal;if(cutoff<4)draft[cutoff]=(draft[cutoff]+1)%m.vocab_size();
  for(int j=0;j<cutoff;++j){if(argmax(b)!=draft[j])throw std::runtime_error("reference argmax");b=ref.decode(draft[j]);}
  auto result=verify_greedy_draft_batched(m,draft,a);if(result.accepted!=std::size_t(cutoff) || result.next_token!=argmax(b) || m.position()!=ref.position())throw std::runtime_error("verification mismatch");
  for(std::size_t j=0;j<b.size();++j){double d=std::abs(double(result.next_logits[j])-b[j]);if(!std::isfinite(d)||d>0.0005+0.0002*std::abs(double(b[j])))throw std::runtime_error("logit mismatch");maxlog=std::max(maxlog,d);++values;}
  for(std::size_t l=0;l<28;++l){std::vector<float> ak,av,bk,bv;m.copy_kv_cache(l,ak,av);ref.copy_kv_cache(l,bk,bv);if(ak.size()!=bk.size() || av.size()!=bv.size())throw std::runtime_error("KV size");for(std::size_t j=0;j<ak.size();++j){auto dk=std::abs(double(ak[j])-bk[j]),dv=std::abs(double(av[j])-bv[j]);if(!std::isfinite(dk)||!std::isfinite(dv)||dk>0.0005+0.0002*std::abs(double(bk[j]))||dv>0.0005+0.0002*std::abs(double(bv[j])))throw std::runtime_error("KV mismatch");maxkv=std::max({maxkv,dk,dv});}}
 }
 std::cout<<"cases=10 logit_values="<<values<<" max_logit_abs="<<maxlog<<" max_kv_abs="<<maxkv<<" failures=0\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

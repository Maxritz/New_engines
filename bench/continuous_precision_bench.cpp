// End-to-end FP32 vs explicitly approximate ggml-Q8 activations.
// A public text file supplies four teacher-forced streams; no sampling or quality
// calculations are included in timed decode. FP32 KV and all logits are retained.
#include "engine/llama_model.h"
#include "engine/tokenizer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
static double nll(const std::vector<float>& x,std::size_t target){float m=*std::max_element(x.begin(),x.end());double z=0;for(auto v:x)z+=std::exp(double(v)-m);return double(m)+std::log(z)-x.at(target);}
static std::vector<std::size_t> top5(const std::vector<float>& x){std::vector<std::size_t> i(x.size());std::iota(i.begin(),i.end(),0);std::partial_sort(i.begin(),i.begin()+5,i.end(),[&](auto a,auto b){return x[a]==x[b]?a<b:x[a]>x[b];});i.resize(5);return i;}
int main(int argc,char** argv){try{
 if(argc!=4 && argc!=5){std::cerr<<"usage: continuous_precision_bench MODEL TEXT MODE(q8|q8-packed|q8-no-head) [CANDIDATE_LOGITS.bin]\n";return 2;}
 const std::string mode=argv[3];if(mode!="q8" && mode!="q8-packed" && mode!="q8-no-head")throw std::invalid_argument("invalid mode");
 std::ifstream in(argv[2],std::ios::binary);if(!in)throw std::runtime_error("cannot open text");const std::string text((std::istreambuf_iterator<char>(in)),{});if(text.size()<10000)throw std::runtime_error("text too short");
 auto tok=engine::SpmTokenizer::from_gguf(argv[1]);std::vector<std::vector<std::int32_t>> ids;
 // Four disjoint 1024-byte windows from the final 8 KiB; offsets are stable.
 for(int i=0;i<4;++i){ids.push_back(tok.encode(text.substr(text.size()-8192+i*1536,1024)));if(ids.back().size()<129)throw std::runtime_error("too few tokens");}
 engine::cpu::LlamaModel ref(argv[1],256,512ull<<20),candidate(argv[1],256,512ull<<20);ref.set_threads(2);candidate.set_threads(2);
 auto setup0=Clock::now();if(!ref.set_packed_q8_head(true))throw std::runtime_error("packed fp32 head unavailable");auto setup1=Clock::now();
 candidate.set_ggml_q8_activations(true);if(mode=="q8-no-head"){candidate.set_ggml_q8_head(false);if(!candidate.set_packed_q8_head(true))throw std::runtime_error("packed fp32 head unavailable");}
 if(mode=="q8-packed" && !candidate.set_integer_q8_head(true))throw std::runtime_error("integer head unavailable");auto setup2=Clock::now();
 for(int i=0;i<4;++i){ref.create_sequence(i);candidate.create_sequence(i);}
 std::vector<std::vector<engine::cpu::SequenceToken>> requests(128);for(int t=0;t<128;++t)for(int i=0;i<4;++i)requests[t].push_back({std::uint64_t(i),ids[i][t]});
 std::ofstream dump;if(argc==5){dump.open(argv[4],std::ios::binary);if(!dump)throw std::runtime_error("cannot open logits dump");}
 double nref=0,ncand=0,sumsq=0,maxabs=0;std::size_t values=0,same1=0,same5=0,overlap=0;
 for(int t=0;t<128;++t){auto a=ref.decode_sequences(requests[t]),b=candidate.decode_sequences(requests[t]);for(int i=0;i<4;++i){
  if(a[i].size()<5 || a[i].size()!=b[i].size())throw std::runtime_error("invalid logits");if(dump.is_open()){dump.write(reinterpret_cast<const char*>(b[i].data()),b[i].size()*sizeof(float));if(!dump)throw std::runtime_error("cannot write logits dump");}auto x=top5(a[i]),y=top5(b[i]);same1+=x[0]==y[0];same5+=x==y;for(auto k:x)overlap+=std::find(y.begin(),y.end(),k)!=y.end();
  nref+=nll(a[i],ids[i][t+1]);ncand+=nll(b[i],ids[i][t+1]);for(std::size_t j=0;j<a[i].size();++j){double d=double(a[i][j])-b[i][j];if(!std::isfinite(d))throw std::runtime_error("nonfinite logits");maxabs=std::max(maxabs,std::abs(d));sumsq+=d*d;++values;}
 }}
 std::cout<<"mode="<<mode<<" text_windows=4 quality_ticks=128 timing_ticks=32 values="<<values<<" top1="<<same1<<"/512 top5_ordered="<<same5<<"/512 top5_overlap="<<overlap<<"/2560 max_abs="<<maxabs<<" rms="<<std::sqrt(sumsq/values)<<" nll_fp32="<<nref/512<<" nll_q8="<<ncand/512<<" delta_nll="<<(ncand-nref)/512<<" ppl_fp32="<<std::exp(nref/512)<<" ppl_q8="<<std::exp(ncand/512)<<"\n";
 std::cout<<"prep_fp32_ms="<<ms(setup0,setup1)<<" prep_candidate_ms="<<ms(setup1,setup2)<<" fp32_head_bytes="<<ref.packed_q8_head_bytes()<<" candidate_fp32_head_bytes="<<candidate.packed_q8_head_bytes()<<" candidate_integer_head_bytes="<<candidate.integer_q8_head_bytes()<<"\n";
 double checksum=0;for(int round=0;round<9;++round)for(int order=0;order<2;++order){bool approx=(round+order)%2;auto& model=approx?candidate:ref;for(int i=0;i<4;++i)model.reset_sequence(i);auto a=Clock::now();for(int tick=0;tick<32;++tick){auto out=model.decode_sequences(requests[tick]);checksum+=out.back()[0];}auto b=Clock::now();if(round>=2)std::cout<<"round="<<round<<" mode="<<(approx?"approx":"fp32")<<" ms="<<ms(a,b)<<"\n";}
 std::cout<<"checksum="<<checksum<<"\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}return 0;}

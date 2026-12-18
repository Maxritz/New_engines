// Offline SFI-inspired support reuse experiment, not an SFI implementation.
// Replays dense FP32 Q/K/V from one layer/head; no model feedback or timing.
#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "engine/tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
struct Capture{std::vector<std::vector<float>> q,k,v;};
static void observe(void* p,const char* name,std::size_t layer,const float* x,std::size_t n){
 if(layer!=0)return;auto& c=*static_cast<Capture*>(p);std::string s(name);
 if(s=="Qcur")c.q.emplace_back(x,x+n);else if(s=="Kcur")c.k.emplace_back(x,x+n);else if(s=="Vcur")c.v.emplace_back(x,x+n);
}
int main(int argc,char** argv){try{
 if(argc!=3){std::cerr<<"usage: sfi_support_probe MODEL TEXT\n";return 2;}
 std::ifstream f(argv[2],std::ios::binary);if(!f)throw std::runtime_error("text missing");std::string text((std::istreambuf_iterator<char>(f)),{});if(text.size()<16000)throw std::runtime_error("text too short");
 auto info=engine::gguf::inspect(argv[1]);bool single_kv=false;for(const auto& meta:info.metadata)if(meta.key=="llama.attention.head_count_kv"){auto v=std::get_if<std::uint64_t>(&meta.typed_value);single_kv=v && *v==1;}
 if(!single_kv)throw std::runtime_error("probe requires explicit single KV head");
 auto tokenizer=engine::SpmTokenizer::from_gguf(argv[1]);auto ids=tokenizer.encode(text.substr(text.size()-16000,12000));if(ids.size()<1024)throw std::runtime_error("too few tokens");
 engine::cpu::LlamaModel m(argv[1],1024,512ull<<20);m.set_threads(2);Capture c;m.set_tensor_observer(observe,&c);for(int i=0;i<1024;++i)m.decode(ids[i]);m.set_tensor_observer(nullptr);
 if(c.k.size()!=1024 || c.q.size()!=1024 || c.v.size()!=1024)throw std::runtime_error("invalid capture count");
 const std::size_t d=c.k[0].size();if(!d || c.q[0].size()<d || c.v[0].size()!=d)throw std::runtime_error("invalid capture shape");
 for(std::size_t end:{256u,512u,1024u}){
  double cos_sum[2]={},mass_sum[2]={},rms_sum[2]={};std::size_t samples=0;std::vector<std::size_t> selected;
  for(std::size_t t=end-64;t<end;++t){
   std::vector<double> prob(t+1);double mx=-std::numeric_limits<double>::infinity();
   for(std::size_t j=0;j<=t;++j){double x=0;for(std::size_t z=0;z<d;++z)x+=double(c.q[t][z])*c.k[j][z];prob[j]=x/std::sqrt(double(d));mx=std::max(mx,prob[j]);}
   double denom=0;for(auto& x:prob){x=std::exp(x-mx);denom+=x;}for(auto& x:prob)x/=denom;
   if((t-(end-64))%16==0){std::vector<std::size_t> order(t+1);std::iota(order.begin(),order.end(),0);std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return prob[a]>prob[b];});selected.assign(order.begin(),order.begin()+std::min<std::size_t>(16,order.size()));continue;}
   std::vector<double> full(d,0);for(std::size_t j=0;j<=t;++j)for(std::size_t z=0;z<d;++z)full[z]+=prob[j]*c.v[j][z];
   for(int mode=0;mode<2;++mode){std::vector<bool> keep(t+1,false);for(std::size_t j=0;j<std::min<std::size_t>(4,t+1);++j)keep[j]=true;for(std::size_t j=t+1-std::min<std::size_t>(32,t+1);j<=t;++j)keep[j]=true;if(mode)for(auto j:selected)keep[j]=true;
    double mass=0;for(std::size_t j=0;j<=t;++j)if(keep[j])mass+=prob[j];std::vector<double> sparse(d,0);for(std::size_t j=0;j<=t;++j)if(keep[j])for(std::size_t z=0;z<d;++z)sparse[z]+=prob[j]*c.v[j][z]/mass;
    double aa=0,bb=0,ab=0,err=0;for(std::size_t z=0;z<d;++z){aa+=full[z]*full[z];bb+=sparse[z]*sparse[z];ab+=full[z]*sparse[z];err+=(full[z]-sparse[z])*(full[z]-sparse[z]);}
    if(aa==0 || bb==0)throw std::runtime_error("zero attention norm");cos_sum[mode]+=ab/std::sqrt(aa*bb);mass_sum[mode]+=mass;rms_sum[mode]+=std::sqrt(err/d);
   }++samples;
  }
  for(int mode=0;mode<2;++mode)std::cout<<"context_end="<<end<<" mode="<<(mode?"reused-top16":"sink4-recent32")<<" samples="<<samples<<" mean_cos="<<cos_sum[mode]/samples<<" mean_rms="<<rms_sum[mode]/samples<<" mean_retained_mass="<<mass_sum[mode]/samples<<'\n';
 }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}return 0;}

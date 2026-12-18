// Offline oracle mask applied to captured SwiGLU; dense down projection only.
// This is not a sparse kernel, router, end-to-end quality test or speed test.
#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "engine/tensor.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
struct Capture{std::vector<float> x,y;std::size_t hidden,width;};
static void observe(void* p,const char* name,std::size_t layer,const float* x,std::size_t n){
 if(layer!=0)return;auto& c=*static_cast<Capture*>(p);
 if(!std::strcmp(name,"ffn_swiglu")){if(n!=4*c.hidden)throw std::runtime_error("hidden shape");c.x.insert(c.x.end(),x,x+n);}
 if(!std::strcmp(name,"ffn_down")){if(n!=4*c.width)throw std::runtime_error("down shape");c.y.insert(c.y.end(),x,x+n);}
}
int main(int argc,char** argv){try{
 if(argc!=2){std::cerr<<"usage: ffn_sparse_effect_probe MODEL.gguf\n";return 2;}
 engine::cpu::Matrix down(engine::gguf::read_tensor(argv[1],"blk.0.ffn_down.weight",512ull<<20));
 Capture c{{},{},down.cols(),down.rows()};engine::cpu::LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);for(int i=0;i<4;++i)m.create_sequence(i);m.set_tensor_observer(observe,&c);
 for(int t=0;t<32;++t){std::vector<engine::cpu::SequenceToken> req;for(int i=0;i<4;++i)req.push_back({std::uint64_t(i),std::int32_t(1+(t*131+i*71+17)%(m.vocab_size()-1))});m.decode_sequences(req);}m.set_tensor_observer(nullptr);
 if(c.x.size()!=128*c.hidden || c.y.size()!=128*c.width)throw std::runtime_error("capture count");
 const std::size_t group=32,ng=(c.hidden+group-1)/group,keep=(ng+1)/2;double maxref=0,errsum=0,base=0,cos_sum=0,maxdiff=0;std::vector<float> x(c.hidden),a(c.width),b(c.width);
 for(std::size_t t=0;t<128;++t){auto in=c.x.data()+t*c.hidden;auto expected=c.y.data()+t*c.width;down.multiply(in,a.data());
  for(std::size_t j=0;j<c.width;++j)maxref=std::max(maxref,std::abs(double(a[j])-expected[j]));
  std::vector<double> energy(ng);for(std::size_t j=0;j<c.hidden;++j)energy[j/group]+=double(in[j])*in[j];std::vector<std::size_t> ix(ng);std::iota(ix.begin(),ix.end(),0);std::stable_sort(ix.begin(),ix.end(),[&](auto p,auto q){return energy[p]>energy[q];});std::vector<bool> active(ng);for(std::size_t j=0;j<keep;++j)active[ix[j]]=true;
  for(std::size_t j=0;j<c.hidden;++j)x[j]=active[j/group]?in[j]:0.f;down.multiply(x.data(),b.data());double aa=0,bb=0,ab=0;
  for(std::size_t j=0;j<c.width;++j){double diff=double(a[j])-b[j];errsum+=diff*diff;base+=double(a[j])*a[j];maxdiff=std::max(maxdiff,std::abs(diff));aa+=double(a[j])*a[j];bb+=double(b[j])*b[j];ab+=double(a[j])*b[j];}if(!aa||!bb)throw std::runtime_error("zero norm");cos_sum+=ab/std::sqrt(aa*bb);
 }
 std::cout<<"streams=4 ticks=32 layer=0 group="<<group<<" groups="<<ng<<" kept="<<keep<<" max_dense_reference_abs="<<maxref<<" relative_rms="<<std::sqrt(errsum/base)<<" mean_cos="<<cos_sum/128<<" max_abs="<<maxdiff<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}return 0;}

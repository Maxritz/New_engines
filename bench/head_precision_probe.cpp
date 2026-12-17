// Real continuous-model activations; Q8 head-only kernel experiment, not model integration.
#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "engine/tensor.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){try{
 if(argc!=2){std::cerr<<"usage: head_precision_probe MODEL.gguf\n";return 2;}
 engine::cpu::LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);for(int i=0;i<4;++i)m.create_sequence(i);
 auto data=engine::gguf::read_tensor(argv[1],"output.weight",512ull<<20);
 engine::cpu::Matrix fp(data),q(std::move(data));if(!fp.prepare_q8_fp32_rows8() || !q.prepare_q8_integer_rows8())throw std::runtime_error("packed Q8 unavailable");
 const auto rows=fp.rows(),cols=fp.cols();std::vector<float> captured;
 struct Capture{std::vector<float>* out;std::size_t width;};Capture cap{&captured,cols};
 m.set_tensor_observer([](void* p,const char* name,std::size_t,const float* x,std::size_t n){auto* c=static_cast<Capture*>(p);if(!std::strcmp(name,"result_norm")){if(n!=4*c->width)throw std::runtime_error("unexpected activation shape");c->out->insert(c->out->end(),x,x+n);}},&cap);
 for(int t=0;t<32;++t){std::vector<engine::cpu::SequenceToken> req;for(int i=0;i<4;++i)req.push_back({std::uint64_t(i),std::int32_t(1+(t*131+i*71+17)%(m.vocab_size()-1))});(void)m.decode_sequences(req);}m.set_tensor_observer(nullptr);
 if(captured.size()!=32*4*cols)throw std::runtime_error("capture count");
 engine::cpu::ThreadPool pool(2);std::vector<float> a(rows*4*32),b(a.size());
 auto run=[&](bool integer){for(int tick=0;tick<32;++tick){const auto* x=captured.data()+tick*4*cols;auto* out=(integer?b:a).data()+tick*4*rows;
  if(integer){auto packed=engine::cpu::pack_ggml_q8_activations(x,4,cols,false);pool.run(2,[&](std::size_t lo,std::size_t hi){const auto first=lo*2,count=(hi-lo)*2;q.multiply_q8(packed.data()+first*(cols/32),out+first*rows,count);});}
  else {const auto groups=(rows+7)/8;pool.run(groups,[&](std::size_t lo,std::size_t hi){const auto first=lo*8,last=std::min(rows,hi*8);if(!fp.multiply_batch4_q8_packed_rows_strided(x,out+first,first,last-first,rows))throw std::runtime_error("fp32 unavailable");});}
 }};
 run(false);run(true);double max_abs=0,sum_sq=0,mean_nll[2]={};std::size_t same=0;auto nll=[](const float* p,std::size_t n,std::size_t target){float max=*std::max_element(p,p+n);double z=0;for(std::size_t i=0;i<n;++i)z+=std::exp(double(p[i]-max));return double(max)+std::log(z)-p[target];};
 for(std::size_t t=0;t<128;++t){const float* x=a.data()+t*rows,*y=b.data()+t*rows;same+=(std::max_element(x,x+rows)-x)==(std::max_element(y,y+rows)-y);auto target=(1+((t/4+1)*131+(t%4)*71+17)%(rows-1));mean_nll[0]+=nll(x,rows,target);mean_nll[1]+=nll(y,rows,target);for(std::size_t j=0;j<rows;++j){double d=std::abs(double(x[j])-y[j]);if(!std::isfinite(d))throw std::runtime_error("non-finite");max_abs=std::max(max_abs,d);sum_sq+=d*d;}}
 std::cout<<"tokens=128 logits="<<a.size()<<" max_abs="<<max_abs<<" rms="<<std::sqrt(sum_sq/a.size())<<" top1="<<same<<"/128 nll_fp="<<mean_nll[0]/128<<" nll_q8="<<mean_nll[1]/128<<" nll_delta="<<(mean_nll[1]-mean_nll[0])/128<<" extra_packed_bytes="<<q.q8_integer_rows8_bytes()<<'\n';
 for(int r=0;r<10;++r)for(int k=0;k<2;++k){bool mode=(r+k)%2;auto start=Clock::now();run(mode);auto stop=Clock::now();std::cout<<"round="<<r<<" mode="<<(mode?"head_q8":"head_fp32")<<" ms="<<std::chrono::duration<double,std::milli>(stop-start).count()<<'\n';}
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}return 0;}

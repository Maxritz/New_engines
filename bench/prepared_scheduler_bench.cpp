#include "engine/llama_model.h"
#include "engine/microbatch.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif
#include <vector>
using Clock=std::chrono::steady_clock;
static long rss(){
#if defined(__unix__) || defined(__APPLE__)
 rusage u{};getrusage(RUSAGE_SELF,&u);return u.ru_maxrss;
#else
 return 0;
#endif
}
int main(int argc,char** argv){try{
 if(argc!=3){std::cerr<<"usage: prepared_scheduler_bench MODEL cache|scheduler\n";return 2;}
 const std::string mode=argv[2];
 if(mode=="cache"){
  engine::cpu::LlamaModel a(argv[1],256,512ull<<20),b(argv[1],256,512ull<<20);
  const auto before=rss();auto t0=Clock::now();if(!a.set_packed_q8_head(true))throw std::runtime_error("packing unavailable");auto t1=Clock::now();auto after1=rss();
  if(!b.set_packed_q8_head(true))throw std::runtime_error("packing unavailable");auto t2=Clock::now();auto after2=rss();
  std::cout<<"first_ms="<<std::chrono::duration<double,std::milli>(t1-t0).count()<<" second_ms="<<std::chrono::duration<double,std::milli>(t2-t1).count()<<" first_bytes="<<a.packed_q8_head_bytes()<<" second_bytes="<<b.packed_q8_head_bytes()<<" peak_before_kib="<<before<<" peak_first_kib="<<after1<<" peak_second_kib="<<after2<<'\n';
  a.create_sequence(0);b.create_sequence(0);auto x=a.decode_sequences({{0,17}}),y=b.decode_sequences({{0,17}});
  if(x.size()!=1 || x[0]!=y[0])throw std::runtime_error("cached packed logits differ");
  a.set_packed_q8_head(false);b.reset_sequence(0);auto z=b.decode_sequences({{0,17}});
  if(z[0]!=y[0])throw std::runtime_error("invalid after clear");
 } else if(mode=="scheduler") {
  engine::cpu::LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);for(int i=0;i<4;++i)m.create_sequence(i);
  double checksum=0;std::vector<float> baseline;for(int round=0;round<8;++round)for(int phase=0;phase<4;++phase){int kind=(round+phase)%4;for(int i=0;i<4;++i)m.reset_sequence(i);engine::cpu::MicrobatchScheduler q(m,4,kind?std::size_t(1<<(kind-1)):4);double maxerr=0,elapsed=0;
   for(int t=0;t<32;++t){std::vector<engine::cpu::SequenceToken> req;for(int i=0;i<4;++i)req.push_back({std::uint64_t(i),std::int32_t(1+(t*131+i*71+17)%(m.vocab_size()-1))});
    std::vector<std::vector<float>> out;auto start=Clock::now();
    if(!kind)out=m.decode_sequences(req);else{for(auto v:req)q.enqueue(v);while(q.pending()){auto r=q.flush();for(auto& row:r.logits)out.push_back(std::move(row));}}
    elapsed+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    checksum+=out.back()[0];
    if(round==0 && kind==0)for(auto& row:out)baseline.insert(baseline.end(),row.begin(),row.end());
    else if(!baseline.empty())for(int i=0;i<4;++i)for(std::size_t j=0;j<out[i].size();++j){auto ref=baseline[(t*4+i)*m.vocab_size()+j];double d=std::abs(double(ref)-out[i][j]);maxerr=std::max(maxerr,d);if(!std::isfinite(out[i][j]) || d>0.0005+0.0002*std::abs(ref))throw std::runtime_error("scheduler logits mismatch");}
   }
   if(round)std::cout<<"round="<<round<<" mode="<<(kind==0?"direct":kind==1?"cap1":kind==2?"cap2":"cap4")<<" ms="<<elapsed<<" max_abs="<<maxerr<<" checksum="<<checksum<<'\n';
  }
 } else throw std::invalid_argument("invalid mode");return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

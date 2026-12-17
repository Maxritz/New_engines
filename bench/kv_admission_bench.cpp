// Admission and first-decode memory/time probe; process peak RSS is Linux-specific.
#include "engine/llama_model.h"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <sys/resource.h>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv){try{
 if(argc!=2){std::cerr<<"usage: kv_admission_bench MODEL.gguf\n";return 2;}
 engine::cpu::LlamaModel m(argv[1],256,512ull<<20);m.set_threads(2);
 constexpr int count=128;auto a=Clock::now();for(int i=0;i<count;++i)m.create_sequence(i);auto b=Clock::now();
 struct rusage u{};getrusage(RUSAGE_SELF,&u);const auto admission_rss=u.ru_maxrss;
 double checksum=0;for(int t=0;t<4;++t)for(int i=0;i<count;i+=4){std::vector<engine::cpu::SequenceToken> batch;for(int j=0;j<4;++j)batch.push_back({std::uint64_t(i+j),std::int32_t(1+(t*131+i+j)%(m.vocab_size()-1))});auto out=m.decode_sequences(batch);checksum+=out.back()[0];}
 auto c=Clock::now();getrusage(RUSAGE_SELF,&u);
 std::cout<<"sequences="<<count<<" context=256 ticks=4 admit_ms="<<std::chrono::duration<double,std::milli>(b-a).count()<<" decode_ms="<<std::chrono::duration<double,std::milli>(c-b).count()<<" admission_peak_rss_kib="<<admission_rss<<" final_peak_rss_kib="<<u.ru_maxrss<<" checksum="<<checksum<<'\n';
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

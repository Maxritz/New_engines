// Synthetic CPU file-cache replay; read bytes are validated against the fixture.
#include "engine/expert_file_cache.h"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
using namespace engine::cpu;
int main(int argc,char** argv){try{
 if(argc!=3 || (std::string(argv[2])!="lru" && std::string(argv[2])!="phase"))return 2;
 constexpr std::size_t size=32768,hot=8,experts=64;
 ExpertFileCache c(argv[1],size*hot);std::uint64_t hash=14695981039346656037ull;
 auto start=std::chrono::steady_clock::now();
 auto read=[&](std::size_t id){auto data=c.read(id*size,size);for(std::size_t i=0;i<data.size();++i){
   auto expected=std::uint8_t((id*13+i*7)%251);if(data[i]!=expected)throw std::runtime_error("fixture mismatch");hash=(hash^data[i])*1099511628211ull;}};
 for(int round=0;round<4;++round){c.set_phase(ExpertCachePhase::Decode);for(int i=0;i<64;++i)read(i%hot);
  if(std::string(argv[2])=="phase")c.set_phase(ExpertCachePhase::Streaming);
  for(std::size_t i=0;i<experts;++i)read(i);
  c.set_phase(ExpertCachePhase::Decode);for(int i=0;i<64;++i)read(i%hot);}
 auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();auto s=c.stats();
 std::cout<<"mode="<<argv[2]<<" elapsed_ms="<<ms<<" fnv64="<<hash<<" hits="<<s.hits<<" misses="<<s.misses<<" file_reads="<<s.file_reads<<" file_bytes="<<s.file_bytes<<" evictions="<<s.evictions<<" peak_resident="<<s.peak_resident_bytes<<'\n';
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

#include "engine/expert_file_cache.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
static void check(bool x){if(!x)throw std::runtime_error("expert cache check failed");}
int main(){const char* path="expert_file_cache_test.tmp";try{
 std::vector<std::uint8_t> bytes(1024);for(std::size_t i=0;i<bytes.size();++i)bytes[i]=std::uint8_t(i*31);
 {std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());check(bool(f));}
 ExpertFileCache cache(path,128);
 auto verify=[&](std::size_t off,std::size_t len){auto v=cache.read(off,len);check(v==std::vector<std::uint8_t>(bytes.begin()+off,bytes.begin()+off+len));check(cache.stats().resident_bytes<=128 && cache.stats().peak_resident_bytes<=128);};
 verify(0,64);verify(64,64);verify(0,64);verify(128,64);check(cache.stats().hits==1 && cache.stats().evictions==1);
 auto before=cache.stats();verify(64,64);check(cache.stats().misses==before.misses+1);
 cache.clear();check(cache.prefetch(0,64));before=cache.stats();verify(0,64);check(cache.stats().hits==before.hits+1);
 // A wrong prediction must not change the true request's bytes.
 check(cache.prefetch(64,64));before=cache.stats();verify(256,64);check(cache.stats().misses==before.misses+1);
 cache.clear();verify(0,64);cache.set_phase(ExpertCachePhase::Streaming);before=cache.stats();
 check(!cache.prefetch(256,64));verify(256,64);verify(320,64);check(cache.stats().resident_bytes==64 && cache.stats().evictions==before.evictions);
 cache.set_phase(ExpertCachePhase::Decode);before=cache.stats();verify(0,64);check(cache.stats().hits==before.hits+1);
 check(!cache.prefetch(0,129));verify(0,129);check(cache.stats().resident_bytes==64);
 before=cache.stats();verify(1024,0);check(cache.prefetch(1024,0));check(cache.stats().file_reads==before.file_reads);
 bool bad=false;try{cache.read(1024,1);}catch(const std::out_of_range&){bad=true;}check(bad);
 bad=false;try{cache.prefetch(std::numeric_limits<std::uint64_t>::max(),2);}catch(const std::out_of_range&){bad=true;}check(bad);
 bad=false;try{cache.set_phase(static_cast<ExpertCachePhase>(42));}catch(const std::invalid_argument&){bad=true;}check(bad);
 std::mt19937 rng(77);for(int i=0;i<2000;++i){if(i%37==0)cache.set_phase(i%74?ExpertCachePhase::Streaming:ExpertCachePhase::Decode);auto len=std::size_t(rng()%200),off=std::size_t(rng()%(1025-len));if(i%3==0)cache.prefetch(off,len);verify(off,len);}
 // Priority/top payload survives ordinary/bottom misses and hints.
 {ExpertFileCache tier(path,64);check(tier.prefetch(0,64,true));auto a=tier.stats();
  check(!tier.prefetch(64,64));check(tier.read(64,64)==std::vector<std::uint8_t>(bytes.begin()+64,bytes.begin()+128));
  check(tier.stats().resident_bytes==64 && tier.stats().evictions==a.evictions);a=tier.stats();
  check(tier.read(0,64)==std::vector<std::uint8_t>(bytes.begin(),bytes.begin()+64));check(tier.stats().hits==a.hits+1);
  check(tier.prefetch(128,64,true));check(tier.stats().evictions==a.evictions+1);}
 ExpertFileCache zero(path,0);check(!zero.prefetch(0,1));check(zero.read(0,1)[0]==bytes[0] && zero.stats().resident_bytes==0);
 // An unexpectedly shortened file produces an error, not zero-filled data.
 {ExpertFileCache truncated(path,128);{std::ofstream f(path,std::ios::binary|std::ios::trunc);f.put('x');check(bool(f));}
  bool short_read=false;try{truncated.read(512,64);}catch(const std::runtime_error&){short_read=true;}
  check(short_read && truncated.stats().resident_bytes==0 && truncated.stats().file_reads==0);}
 std::remove(path);std::cout<<"Expert file cache tests passed\n";return 0;
 }catch(const std::exception& e){std::remove(path);std::cerr<<e.what()<<'\n';return 1;}}

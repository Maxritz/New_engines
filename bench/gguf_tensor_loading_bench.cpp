// Compare one validated tensor session with the legacy one-inspection-per-read
// API. Memory/page cache is uncontrolled. This is not an inference benchmark.
#include "engine/gguf.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){try{
 if(argc!=2)throw std::invalid_argument("usage: gguf_tensor_loading_bench MODEL.gguf");
 auto inventory=engine::gguf::inspect(argv[1]);std::vector<std::string> names;
 for(const auto&t:inventory.tensors){if(!t.byte_size)throw std::invalid_argument("unknown tensor extent");names.push_back(t.name);}
 if(names.empty())throw std::invalid_argument("model has no tensors");
 std::uint64_t checksum[2]={};std::vector<double> timings[2];
 for(int round=0;round<6;++round)for(int order=0;order<2;++order){const int mode=(round+order)%2;std::uint64_t hash=14695981039346656037ull,bytes=0;
  auto start=Clock::now();
  auto consume=[&](const engine::gguf::TensorData& t){bytes+=t.bytes.size();hash^=t.bytes.size();hash*=1099511628211ull;for(std::size_t i=0;i<t.bytes.size();i+=4096){hash^=t.bytes[i];hash*=1099511628211ull;}};
  if(mode){engine::gguf::TensorFile file(argv[1]);for(const auto& name:names)consume(file.read(name,inventory.file_size));}
  else for(const auto& name:names)consume(engine::gguf::read_tensor(argv[1],name,inventory.file_size));
  auto end=Clock::now();if(round==0)checksum[mode]=hash;else if(hash!=checksum[mode])throw std::runtime_error("hash changed across rounds");
  if(round>=2)timings[mode].push_back(std::chrono::duration<double,std::milli>(end-start).count());
  if(bytes>inventory.file_size)throw std::runtime_error("invalid tensor byte count");
 }
 if(checksum[0]!=checksum[1])throw std::runtime_error("session and legacy mismatch");
 std::uint64_t bytes=0;for(const auto&t:inventory.tensors)bytes+=t.byte_size;
 for(int mode=0;mode<2;++mode){auto samples=timings[mode];std::sort(samples.begin(),samples.end());double median=(samples[1]+samples[2])/2;
  std::cout<<"mode="<<(mode?"validated_session":"legacy_per_tensor")<<" tensors="<<names.size()<<" metadata_inspections_per_timed_pass="<<(mode?1:names.size())<<" weight_bytes="<<bytes<<" median_ms="<<median<<" samples_ms=";for(auto x:timings[mode])std::cout<<x<<',';std::cout<<" sparse_checksum="<<checksum[mode]<<" warmup=2 page_cache=uncontrolled\n";}
}catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}}

// Optional CPU activation pack comparison against the pinned ggml CPU trait.
#include "engine/quant.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
int main(){try{ggml_cpu_init();auto* trait=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);if(!trait||!trait->from_float)throw std::runtime_error("CPU trait missing");std::mt19937 rng(172);std::size_t checked=0;for(int trial=0;trial<1000;++trial){std::vector<float>x(1024);for(auto& v:x)v=float(int(rng()%20001)-10000)/93;for(std::size_t b=0;b<x.size()/32;++b){x[b*32]=127.f;x[b*32+1]=.5f;x[b*32+2]=-2.5f;}
 std::vector<std::uint8_t> ref((x.size()/32)*34);trait->from_float(x.data(),ref.data(),x.size());auto got=engine::cpu::pack_ggml_cpu_q8_activations(x.data(),1,x.size());for(std::size_t b=0;b<got.size();++b){if(got[b].scale!=engine::cpu::fp16_to_fp32(ref.data()+b*34))throw std::runtime_error("scale mismatch");for(int i=0;i<32;++i){if(got[b].values[i]!=std::int8_t(ref[b*34+2+i]))throw std::runtime_error("value mismatch");++checked;}}}
 std::cout<<"ggml CPU q8 values="<<checked<<" exact\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

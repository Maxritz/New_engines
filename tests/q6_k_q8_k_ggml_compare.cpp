// Optional independent Q6_K x Q8_K matrix comparison against ggml CPU.
#include "engine/quant.h"
#include "engine/tensor.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
int main(){try{ggml_cpu_init();auto* wt=ggml_get_type_traits(GGML_TYPE_Q6_K);auto* at=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);auto* cpu=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K);if(!wt||!at||!cpu||!wt->from_float_ref||!at->from_float||!cpu->vec_dot)throw std::runtime_error("traits unavailable");std::mt19937 rng(6811);double max=0;std::size_t checked=0;
 for(int test=0;test<400;++test){constexpr int cols=512,rows=3,n=2;std::vector<float>w(rows*cols),x(n*cols),y(rows*n);for(auto& v:w)v=float(int(rng()%10001)-5000)/361;for(auto& v:x)v=float(int(rng()%10001)-5000)/271;std::vector<std::uint8_t> qw(rows*(cols/256)*210),qx(n*(cols/256)*292);wt->from_float_ref(w.data(),qw.data(),rows*cols);at->from_float(x.data(),qx.data(),n*cols);auto p=engine::cpu::pack_ggml_q8_activations(x.data(),n,cols,true);
  for(int group=0;group<n*cols/256;++group){float scale;std::memcpy(&scale,qx.data()+group*292,4);for(int j=0;j<256;++j){auto& a=p[group*8+j/32];if(a.scale!=scale||a.values[j%32]!=std::int8_t(qx[group*292+4+j]))throw std::runtime_error("Q8_K packing mismatch");}}
  engine::gguf::Tensor d{};d.type=14;d.dimensions={cols,rows};d.byte_size=qw.size();engine::cpu::Matrix m({d,qw});m.multiply_q8(p.data(),y.data(),n);for(int t=0;t<n;++t)for(int r=0;r<rows;++r){float ref=0;cpu->vec_dot(cols,&ref,0,qw.data()+r*(cols/256)*210,0,qx.data()+t*(cols/256)*292,0,1);double err=std::abs(y[t*rows+r]-ref);max=std::max(max,err);if(err>0.0005+std::abs(ref)*3e-6)throw std::runtime_error("Q6_K dot mismatch");++checked;}}
 std::cout<<"Q6_K x Q8_K ggml dots="<<checked<<" max_abs="<<max<<"\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

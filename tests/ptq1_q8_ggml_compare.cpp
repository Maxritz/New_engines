// Optional independent PTQ1_0 x Q8_0 dot parity against pinned ggml CPU.
#include "engine/quant.h"
#include "engine/tensor.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
int main(){try{
    ggml_cpu_init();auto* weight_traits=ggml_get_type_traits(GGML_TYPE_PTQ1_0);auto* act_traits=ggml_get_type_traits(GGML_TYPE_Q8_0);auto* cpu=ggml_get_type_traits_cpu(GGML_TYPE_PTQ1_0);
    if(!weight_traits||!act_traits||!cpu||!weight_traits->from_float_ref||!act_traits->from_float_ref||!cpu->vec_dot||cpu->vec_dot_type!=GGML_TYPE_Q8_0)throw std::runtime_error("reference unavailable");
    std::mt19937 rng(42249);double maxerr=0;std::size_t checked=0;
    for(int trial=0;trial<500;++trial){constexpr std::size_t cols=384,rows=3,count=2;
        std::vector<float>w(rows*cols),x(count*cols),y(rows*count);for(auto& a:w)a=float(int(rng()%10001)-5000)/701;for(auto& a:x)a=float(int(rng()%10001)-5000)/811;
        std::vector<std::uint8_t> qw(rows*(cols/128)*28),qx(count*(cols/32)*34);weight_traits->from_float_ref(w.data(),qw.data(),rows*cols);act_traits->from_float_ref(x.data(),qx.data(),count*cols);
        auto packed=engine::cpu::pack_ggml_q8_activations(x.data(),count,cols,false);
        for(std::size_t i=0;i<packed.size();++i){float scale=engine::cpu::fp16_to_fp32(qx.data()+i*34);if(packed[i].scale!=scale)throw std::runtime_error("Q8 scale mismatch");for(int k=0;k<32;++k)if(packed[i].values[k]!=std::int8_t(qx[i*34+2+k]))throw std::runtime_error("Q8 element mismatch");}
        engine::gguf::Tensor d{};d.type=143;d.dimensions={cols,rows};d.byte_size=qw.size();engine::cpu::Matrix matrix({d,qw});if(!matrix.supports_q8_activations())throw std::runtime_error("PTQ matrix Q8 not dispatched");matrix.multiply_q8(packed.data(),y.data(),count);
        for(std::size_t t=0;t<count;++t)for(std::size_t r=0;r<rows;++r){float ref=0;cpu->vec_dot(cols,&ref,0,qw.data()+r*(cols/128)*28,0,qx.data()+t*(cols/32)*34,0,1);double err=std::abs(ref-y[t*rows+r]);maxerr=std::max(maxerr,err);if(err>1e-4+std::abs(ref)*2e-6)throw std::runtime_error("PTQ Q8 dot mismatch");++checked;}
    }
    std::cout<<"PTQ1_0 x Q8_0 ggml dots="<<checked<<" max_abs="<<maxerr<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

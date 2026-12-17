// Optional real-file tensor parity check; link with locally built ggml-base.
#include "engine/gguf.h"
#include "engine/tensor.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
extern "C" {
void dequantize_row_q5_0(const void*,float*,std::int64_t);
void dequantize_row_q5_1(const void*,float*,std::int64_t);
void dequantize_row_q8_0(const void*,float*,std::int64_t);
void dequantize_row_q4_K(const void*,float*,std::int64_t);
void dequantize_row_iq4_nl(const void*,float*,std::int64_t);
}
int main(int argc,char** argv) {
    if(argc!=2) { std::cerr<<"usage: model_tensor_compare model.gguf\n"; return 2; }
    try {
        const auto model=engine::gguf::inspect(argv[1]); std::size_t checked=0;
        using Fn=void (*)(const void*,float*,std::int64_t);
        std::mt19937 rng(55);
        for(const auto& t:model.tensors) {
            if(t.dimensions.size()!=2) continue;
            Fn fn=nullptr;
            switch(t.type) { case 6:fn=dequantize_row_q5_0;break; case 7:fn=dequantize_row_q5_1;break;
                case 8:fn=dequantize_row_q8_0;break; case 12:fn=dequantize_row_q4_K;break; case 20:fn=dequantize_row_iq4_nl;break;
                default:throw std::runtime_error("unsupported parity tensor type: "+t.name); }
            auto data=engine::gguf::read_tensor(argv[1],t.name,512ULL*1024*1024);
            const std::size_t cols=t.dimensions[0], rows=t.dimensions[1], row_bytes=data.bytes.size()/rows;
            engine::cpu::Matrix matrix(data); std::vector<float> ref(cols), got(cols), x(cols), results(rows);
            for(auto& v:x) v=float(int(rng()%101)-50)/50;
            matrix.multiply(x.data(),results.data());
            for(auto r:{std::size_t(0),rows/2,rows-1}) {
                fn(data.bytes.data()+r*row_bytes,ref.data(),cols); matrix.row(r,got.data()); double dot=0;
                for(std::size_t i=0;i<cols;++i) {
                    if(std::abs(got[i]-ref[i])>1e-5f*std::max(1.f,std::abs(ref[i]))) throw std::runtime_error("row mismatch: "+t.name);
                    dot+=double(ref[i])*x[i];
                }
                if(std::abs(results[r]-dot)>1e-3*std::max(1.,std::abs(dot))) throw std::runtime_error("GEMV mismatch: "+t.name);
            }
            ++checked;
        }
        std::cout<<checked<<" real model matrices: 3 rows and GEMV each matched ggml\n";
        return checked?0:1;
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

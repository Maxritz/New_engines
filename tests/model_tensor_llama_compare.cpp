// Optional real-file tensor parity check; link with locally built ggml-base.
#include "engine/gguf.h"
#include "engine/tensor.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <iostream>
#include <random>
#include <vector>
extern "C" {
void dequantize_row_q5_0(const void*,float*,std::int64_t);
void dequantize_row_q5_1(const void*,float*,std::int64_t);
void dequantize_row_q8_0(const void*,float*,std::int64_t);
void dequantize_row_q6_K(const void*,float*,std::int64_t);
void dequantize_row_q4_K(const void*,float*,std::int64_t);
void dequantize_row_iq4_nl(const void*,float*,std::int64_t);
void dequantize_row_iq4_xs(const void*,float*,std::int64_t);
}
int main(int argc,char** argv) {
    if(argc!=2) { std::cerr<<"usage: model_tensor_compare model.gguf\n"; return 2; }
    try {
        const auto model=engine::gguf::inspect(argv[1]); std::size_t checked=0, expert_tensors=0, expert_planes=0;
        using Fn=void (*)(const void*,float*,std::int64_t);
        std::mt19937 rng(55);
        for(const auto& t:model.tensors) {
            if(t.dimensions.size()!=2 && t.dimensions.size()!=3) continue;
            Fn fn=nullptr;
            switch(t.type) { case 6:fn=dequantize_row_q5_0;break; case 7:fn=dequantize_row_q5_1;break;
                case 8:fn=dequantize_row_q8_0;break; case 12:fn=dequantize_row_q4_K;break; case 14:fn=dequantize_row_q6_K;break; case 0:break; case 20:fn=dequantize_row_iq4_nl;break; case 23:fn=dequantize_row_iq4_xs;break;
                default:throw std::runtime_error("unsupported parity tensor type: "+t.name); }
            auto data=engine::gguf::read_tensor(argv[1],t.name,512ULL*1024*1024);
            const std::size_t cols=t.dimensions[0], rows_per_expert=t.dimensions[1];
            const std::size_t experts=t.dimensions.size()==3?t.dimensions[2]:1;
            if(!cols || !rows_per_expert || !experts || rows_per_expert>std::numeric_limits<std::size_t>::max()/experts)
                throw std::runtime_error("invalid dimensions: "+t.name);
            const std::size_t rows=rows_per_expert*experts;
            if(data.bytes.size()%rows) throw std::runtime_error("invalid row stride: "+t.name);
            const std::size_t row_bytes=data.bytes.size()/rows;
            // GGUF stores experts as contiguous [cols, rows] planes. Flatten only
            // the descriptor; the original byte stream remains independently read.
            auto flat=data; flat.descriptor.dimensions={cols,rows};
            engine::cpu::Matrix matrix(std::move(flat)); std::vector<float> ref(cols), got(cols), x(cols), results(rows);
            for(auto& v:x) v=float(int(rng()%101)-50)/50;
            matrix.multiply(x.data(),results.data());
            for(std::size_t expert=0;expert<experts;++expert) for(auto local:{std::size_t(0),rows_per_expert/2,rows_per_expert-1}) {
                const auto r=expert*rows_per_expert+local;
                if(fn) fn(data.bytes.data()+r*row_bytes,ref.data(),cols);
                else { if(row_bytes!=cols*sizeof(float)) throw std::runtime_error("invalid F32 row"); std::memcpy(ref.data(),data.bytes.data()+r*row_bytes,row_bytes); } matrix.row(r,got.data()); double dot=0;
                for(std::size_t i=0;i<cols;++i) {
                    if(!std::isfinite(got[i]) || !std::isfinite(ref[i]) || std::abs(got[i]-ref[i])>1e-5f*std::max(1.f,std::abs(ref[i]))) throw std::runtime_error("row mismatch: "+t.name);
                    dot+=double(ref[i])*x[i];
                }
                if(!std::isfinite(results[r]) || !std::isfinite(dot) || std::abs(results[r]-dot)>1e-3*std::max(1.,std::abs(dot))) throw std::runtime_error("GEMV mismatch: "+t.name);
            }
            ++checked; if(t.dimensions.size()==3) { ++expert_tensors; expert_planes+=experts; }
        }
        std::cout<<checked<<" tensors ("<<expert_tensors<<" expert tensors, "<<expert_planes<<" expert planes): 3 rows per plane and GEMV matched ggml (F32 copied directly)\n";
        return checked?0:1;
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

// Optional independent check against a locally built llama.cpp/ggml.
#include "engine/tensor.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
extern "C" {
void dequantize_row_q4_0(const void*,float*,std::int64_t);
void dequantize_row_q5_0(const void*,float*,std::int64_t);
void dequantize_row_q5_1(const void*,float*,std::int64_t);
void dequantize_row_iq4_nl(const void*,float*,std::int64_t);
void dequantize_row_q8_0(const void*,float*,std::int64_t);
void dequantize_row_q3_K(const void*,float*,std::int64_t);
void dequantize_row_q4_K(const void*,float*,std::int64_t);
void dequantize_row_q5_K(const void*,float*,std::int64_t);
void dequantize_row_q6_K(const void*,float*,std::int64_t);
}
int main() {
    using Fn=void (*)(const void*,float*,std::int64_t);
    struct Type { int id,bytes,cols,scale; Fn fn; };
    const Type types[]={ {2,18,32,0,dequantize_row_q4_0}, {8,34,32,0,dequantize_row_q8_0}, {6,22,32,0,dequantize_row_q5_0},
        {7,24,32,0,dequantize_row_q5_1}, {20,18,32,0,dequantize_row_iq4_nl},
        {11,110,256,108,dequantize_row_q3_K}, {12,144,256,0,dequantize_row_q4_K},
        {13,176,256,0,dequantize_row_q5_K}, {14,210,256,208,dequantize_row_q6_K} };
    std::mt19937 rng(42);
    for (const auto& type:types) for(int sample=0;sample<200;++sample) {
        std::vector<std::uint8_t> p(type.bytes); for(auto& v:p) v=std::uint8_t(rng());
        // Make half scale fields finite, but vary sign and magnitude.
        p[type.scale]=std::uint8_t(rng()); p[type.scale+1]=std::uint8_t((rng()%14+1)<<2);
        if(type.id==7 || type.id==12 || type.id==13) { p[2]=std::uint8_t(rng()); p[3]=std::uint8_t((rng()%14+1)<<2); }
        engine::gguf::Tensor t{}; t.type=type.id; t.dimensions={std::uint64_t(type.cols),1}; t.byte_size=p.size();
        engine::cpu::Matrix matrix({t,p}); std::vector<float> got(type.cols),ref(type.cols),x(type.cols);
        matrix.row(0,got.data()); type.fn(p.data(),ref.data(),type.cols);
        double reference_dot=0;
        for(int i=0;i<type.cols;++i) {
            if(std::abs(got[i]-ref[i])>1e-5f*std::max(1.f,std::abs(ref[i]))) {
                std::cerr << "row mismatch type="<<type.id<<" sample="<<sample<<" i="<<i<<" got="<<got[i]<<" ref="<<ref[i]<<"\n"; return 1;
            }
            x[i]=float(int(rng()%101)-50)/50; reference_dot+=double(ref[i])*x[i];
        }
        float result; matrix.multiply(x.data(),&result);
        if(type.id==8 && matrix.prepare_q8_fp32_rows8()) {float packed_result;matrix.multiply(x.data(),&packed_result);if(std::abs(packed_result-reference_dot)>1e-3*std::max(1.,std::abs(reference_dot))){std::cerr<<"packed head mismatch sample="<<sample<<'\n';return 1;}}
        if(std::abs(result-reference_dot)>1e-3*std::max(1.,std::abs(reference_dot))) {
            std::cerr << "dot mismatch type="<<type.id<<" sample="<<sample<<'\n'; return 1;
        }
    }
    std::cout << "1800 independent quant row and GEMV comparisons passed\n";
}

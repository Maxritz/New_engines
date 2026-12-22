// Optional independent reference test. Compile against the pinned ggml build;
// this executable is not part of the default engine build.
#include "engine/quant.h"
#include "engine/tensor.h"
#include "ggml.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
int main(){try {
    const auto* traits=ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    if(!traits || traits->blck_size!=128 || traits->type_size!=28 || !traits->to_float || !traits->from_float_ref)throw std::runtime_error("incompatible ggml PTQ1_0 reference");
    std::mt19937 rng(97531);std::size_t checked=0;double maxdiff=0;
    for(int trial=0;trial<1000;++trial){
        constexpr std::size_t rows=3,cols=384;std::vector<std::uint8_t> bytes(rows*(cols/128)*28);
        std::vector<float> original(rows*cols),reference(rows*cols),got(cols),input(cols),output(rows);
        for(auto& v:original)v=float(int(rng()%20001)-10000)/1377.f;
        for(std::size_t r=0;r<rows;++r)traits->from_float_ref(original.data()+r*cols,bytes.data()+r*(cols/128)*28,cols);
        traits->to_float(bytes.data(),reference.data(),rows*cols);
        engine::gguf::Tensor desc{};desc.name="ptq";desc.type=143;desc.dimensions={cols,rows};desc.byte_size=bytes.size();
        engine::cpu::Matrix matrix({desc,bytes});
        for(std::size_t r=0;r<rows;++r){matrix.row(r,got.data());for(std::size_t i=0;i<cols;++i){if(got[i]!=reference[r*cols+i])throw std::runtime_error("ggml dequant mismatch");++checked;}}
        for(auto& v:input)v=float(int(rng()%1001)-500)/313.f;matrix.multiply(input.data(),output.data());
        for(std::size_t r=0;r<rows;++r){double ref=0;for(std::size_t j=0;j<cols;++j)ref+=double(reference[r*cols+j])*input[j];const double diff=std::abs(ref-output[r]);maxdiff=std::max(maxdiff,diff);if(diff>0.002+0.00002*std::abs(ref))throw std::runtime_error("matrix dot mismatch");}
    }
    std::cout<<"ggml PTQ1_0 values checked="<<checked<<" exact_dequant=yes matrix_max_abs="<<maxdiff<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}

// Optional independent PTQ1_0 tensor check against a pinned ggml build.
#include "engine/gguf.h"
#include "engine/tensor.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char** argv){if(argc!=2){std::cerr<<"usage: ptq1_real_ggml_compare MODEL.gguf\n";return 2;}try{
    const auto* tr=ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    if(!tr||tr->blck_size!=128||tr->type_size!=28||!tr->to_float)throw std::runtime_error("incompatible ggml reference");
    auto file=engine::gguf::inspect(argv[1]);std::size_t tensors=0,values=0,dots=0;double maxdot=0;
    for(const auto& d:file.tensors){
        if(d.type!=143 || d.dimensions.size()!=2 || d.byte_size>(8ull<<20))continue;
        auto raw=engine::gguf::read_tensor(argv[1],d.name,8ull<<20);const auto cols=std::size_t(d.dimensions[0]),rows=std::size_t(d.dimensions[1]);
        engine::cpu::Matrix m(raw);std::vector<float> row(cols),ref(cols),input(cols),out(1);
        for(std::size_t i=0;i<cols;++i)input[i]=float(int((i*37+13)%1001)-500)/503.f;
        for(std::size_t sample=0;sample<4;++sample){const auto r=(rows-1)*sample/3;
            tr->to_float(raw.bytes.data()+r*(cols/128)*28,ref.data(),cols);m.row(r,row.data());
            double dot=0;for(std::size_t c=0;c<cols;++c){if(row[c]!=ref[c])throw std::runtime_error("dequant mismatch in "+d.name);dot+=double(ref[c])*input[c];++values;}
            m.multiply_rows(input.data(),out.data(),r,1);double diff=std::abs(out[0]-dot);maxdot=std::max(maxdot,diff);
            if(diff>0.002+0.00005*std::abs(dot))throw std::runtime_error("dot mismatch in "+d.name);++dots;
        }
        ++tensors;
    }
    if(!tensors)throw std::runtime_error("no eligible PTQ tensors");
    std::cout<<"real PTQ tensors="<<tensors<<" sampled_values="<<values<<" exact_dequant=yes dots="<<dots<<" max_abs_vs_f64_dequant_dot="<<maxdot<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}

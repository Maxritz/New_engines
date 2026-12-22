// Compare the native signed normalized FWHT against a dense ggml matmul.
#include "engine/ops.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
int main(){try{std::mt19937 rng(5551);double maxerror=0;std::size_t checked=0;
    for(int n:{2,8,32,128,512}){ggml_init_params ip{};ip.mem_size=16*1024*1024;auto* ctx=ggml_init(ip);if(!ctx)throw std::runtime_error("ggml init");
        auto* h=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,n);auto* x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,3);auto* hw=(float*)h->data;auto* xv=(float*)x->data;const float scale=1.f/std::sqrt(float(n));
        for(int r=0;r<n;++r)for(int c=0;c<n;++c){unsigned bits=r&c,parity=0;while(bits){parity^=bits&1;bits>>=1;}hw[r*n+c]=parity?-scale:scale;}
        std::vector<std::int32_t> signs(3*n);std::vector<float> input(3*n),native(3*n);for(int i=0;i<3*n;++i){input[i]=float(int(rng()%2001)-1000)/317;signs[i]=i%3?1:-1;xv[i]=input[i]*signs[i];}native=input;
        auto* result=ggml_mul_mat(ctx,h,x);auto* graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,result);if(ggml_graph_compute_with_ctx(ctx,graph,1)!=GGML_STATUS_SUCCESS)throw std::runtime_error("ggml compute");
        if(!engine::cpu::prism_hadamard(native.data(),native.size(),n,signs.data(),false))throw std::runtime_error("native transform failed");
        for(std::size_t i=0;i<native.size();++i){auto err=std::abs(native[i]-((float*)result->data)[i]);maxerror=std::max(maxerror,double(err));if(err>1e-4)throw std::runtime_error("ggml mismatch");++checked;}
        if(!engine::cpu::prism_hadamard(native.data(),native.size(),n,signs.data(),true))throw std::runtime_error("inverse failed");for(std::size_t i=0;i<native.size();++i)if(std::abs(native[i]-input[i])>1e-5)throw std::runtime_error("inverse mismatch");ggml_free(ctx);
    }
    std::cout<<"prism transform ggml values="<<checked<<" max_abs="<<maxerror<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

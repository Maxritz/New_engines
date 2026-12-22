// Text-only Qwen3.5 IMRoPE vs pinned ggml, including partial dimensions.
#include "engine/ops.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(){try{double maxerr=0;std::size_t checked=0;for(int width:{32,64,128})for(int dims:{16,32})for(int position:{0,1,127,4096})for(float scale:{1.f,.5f}){
 ggml_init_params ip{};ip.mem_size=4*1024*1024;auto* ctx=ggml_init(ip);if(!ctx)throw std::runtime_error("ggml init");auto* x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,3,1);std::vector<float> native(width*3);for(std::size_t i=0;i<native.size();++i)native[i]=float(int(i%31)-15)/17;std::memcpy(x->data,native.data(),native.size()*4);
 auto* pos=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,4);for(int i=0;i<4;++i)((int*)pos->data)[i]=position;int sections[4]={4,2,2,0};auto* out=ggml_rope_multi(ctx,x,pos,nullptr,dims,sections,GGML_ROPE_TYPE_IMROPE,4096,1000000.f,scale,0.f,1.f,32.f,1.f);auto* graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,out);if(ggml_graph_compute_with_ctx(ctx,graph,1)!=GGML_STATUS_SUCCESS)throw std::runtime_error("ggml compute");
 for(int h=0;h<3;++h)if(!engine::cpu::rope_qwen35_text(native.data()+h*width,width,dims,position,1000000.f,scale))throw std::runtime_error("native rope");for(std::size_t i=0;i<native.size();++i){double e=std::abs(native[i]-((float*)out->data)[i]);maxerr=std::max(maxerr,e);if(e>1e-5)throw std::runtime_error("rope mismatch");++checked;}ggml_free(ctx);
 }std::cout<<"Qwen35 text RoPE vs ggml values="<<checked<<" max_abs="<<maxerr<<"\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

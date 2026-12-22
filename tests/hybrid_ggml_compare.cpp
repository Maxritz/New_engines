// Independent optional comparison against pinned ggml CPU operators.
#include "engine/hybrid.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
static void run_graph(ggml_context* ctx,ggml_tensor* output){auto* graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,output);if(ggml_graph_compute_with_ctx(ctx,graph,1)!=GGML_STATUS_SUCCESS)throw std::runtime_error("ggml graph failed");}
int main(){try{
    std::mt19937 rng(8273);double max_state=0,max_out=0,max_conv=0;std::size_t compared=0;
    for(int trial=0;trial<40;++trial){const int d=trial%2?16:32,kh=trial%3?2:1,vh=kh*2,tokens=1+trial%7,channels=7,kernel=1+trial%5;
        ggml_init_params p{};p.mem_size=8*1024*1024;auto* ctx=ggml_init(p);if(!ctx)throw std::runtime_error("ggml allocation failed");
        auto make=[&](int a,int b,int c,int e){return ggml_new_tensor_4d(ctx,GGML_TYPE_F32,a,b,c,e);};
        auto* q=make(d,kh,tokens,1);auto* k=make(d,kh,tokens,1);auto* v=make(d,vh,tokens,1);auto* g=make(1,vh,tokens,1);auto* beta=make(1,vh,tokens,1);auto* state=make(d,d,vh,1);
        auto fill=[&](ggml_tensor* t){auto* x=(float*)t->data;for(int i=0;i<ggml_nelements(t);++i)x[i]=float(int(rng()%2001)-1000)/3000.f;};fill(q);fill(k);fill(v);fill(g);fill(beta);fill(state);
        auto* gout=ggml_gated_delta_net_ext(ctx,q,k,v,g,beta,state,nullptr,nullptr,nullptr,nullptr,false);run_graph(ctx,gout);
        engine::cpu::HybridState local(d,kh,vh,channels,kernel);auto initial=local.snapshot();std::memcpy(initial.recurrent.data(),state->data,initial.recurrent.size()*4);local.restore(initial);
        std::vector<float> result(tokens*vh*d);for(int t=0;t<tokens;++t)local.delta_step((float*)q->data+t*kh*d,(float*)k->data+t*kh*d,(float*)v->data+t*vh*d,(float*)g->data+t*vh,(float*)beta->data+t*vh,result.data()+t*vh*d);
        auto* ref=(float*)gout->data;for(std::size_t i=0;i<result.size();++i){double e=std::abs(ref[i]-result[i]);max_out=std::max(max_out,e);if(e>1e-5)throw std::runtime_error("DeltaNet output mismatch");++compared;}
        auto last=local.snapshot();for(std::size_t i=0;i<last.recurrent.size();++i){double e=std::abs(ref[result.size()+i]-last.recurrent[i]);max_state=std::max(max_state,e);if(e>1e-5)throw std::runtime_error("DeltaNet state mismatch");++compared;}
        auto* conv_in=make(kernel-1+tokens,channels,1,1);auto* conv_k=make(kernel,channels,1,1);fill(conv_in);fill(conv_k);auto* conv_out=ggml_ssm_conv(ctx,conv_in,conv_k);run_graph(ctx,conv_out);
        engine::cpu::HybridState cv(d,kh,vh,channels,kernel);auto cs=cv.snapshot();auto* ci=(float*)conv_in->data;
        for(int t=0;t<kernel-1;++t)for(int c=0;c<channels;++c)cs.convolution[t*channels+c]=ci[c*(kernel-1+tokens)+t];cv.restore(cs);
        std::vector<float> x(channels),y(channels);for(int t=0;t<tokens;++t){for(int c=0;c<channels;++c)x[c]=ci[c*(kernel-1+tokens)+kernel-1+t];cv.convolution_step(x.data(),(float*)conv_k->data,y.data());for(int c=0;c<channels;++c){double e=std::abs(y[c]-((float*)conv_out->data)[t*channels+c]);max_conv=std::max(max_conv,e);if(e>1e-5)throw std::runtime_error("convolution mismatch");++compared;}}
        ggml_free(ctx);
    }
    std::cout<<"ggml hybrid values="<<compared<<" delta_out_max="<<max_out<<" state_max="<<max_state<<" conv_max="<<max_conv<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}

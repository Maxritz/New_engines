// Optional end-to-end Qwen3.5 linear mixer vs independently composed ggml ops.
#include "engine/qwen35_mixer.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using engine::cpu::Matrix;using engine::cpu::Qwen35LinearMixer;
static Matrix mat(std::size_t cols,std::size_t rows,const std::vector<float>& w){engine::gguf::Tensor d{};d.type=0;d.dimensions={cols,rows};d.byte_size=w.size()*4;std::vector<std::uint8_t>b(d.byte_size);std::memcpy(b.data(),w.data(),b.size());return Matrix({d,std::move(b)});}
static void compute(ggml_context* ctx,ggml_tensor* t){auto* gf=ggml_new_graph(ctx);ggml_build_forward_expand(gf,t);if(ggml_graph_compute_with_ctx(ctx,gf,1)!=GGML_STATUS_SUCCESS)throw std::runtime_error("ggml compute failed");}
int main(){try{std::mt19937 rng(12091);double maxout=0,maxstate=0;std::size_t checked=0;
 for(int trial=0;trial<12;++trial){const int d=trial%2?8:16,kh=trial%3?2:1,vh=2*kh,width=16,kernel=1+trial%4,channels=d*(2*kh+vh),val=d*vh;constexpr float eps=1e-5f;
  auto randvec=[&](int n){std::vector<float>x(n);for(auto& v:x)v=float(int(rng()%2001)-1000)/4000;return x;};
  auto qkv=randvec(width*channels),z=randvec(width*val),b=randvec(width*vh),a=randvec(width*vh),o=randvec(val*width),conv=randvec(kernel*channels),dt=randvec(vh),aw=randvec(vh),norm=randvec(d);
  Qwen35LinearMixer::Weights weights{mat(width,channels,qkv),mat(width,val,z),mat(width,vh,b),mat(width,vh,a),mat(val,width,o),conv,dt,aw,norm};Qwen35LinearMixer mix(width,d,kh,vh,kernel,eps,std::move(weights));
  std::vector<float> history((kernel-1)*channels),state(d*d*vh);
  for(int token=0;token<5;++token){auto input=randvec(width);std::vector<float> out(width);mix.step(input.data(),out.data());
   ggml_init_params ip{};ip.mem_size=16*1024*1024;auto* ctx=ggml_init(ip);if(!ctx)throw std::runtime_error("ggml init");
   auto weight=[&](int cols,int rows,const std::vector<float>& data){auto* t=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,cols,rows);std::memcpy(t->data,data.data(),data.size()*4);return t;};
   auto vector=[&](const std::vector<float>& data){auto* t=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,data.size());std::memcpy(t->data,data.data(),data.size()*4);return t;};
   auto* x=vector(input);auto* q_proj=ggml_mul_mat(ctx,weight(width,channels,qkv),x);compute(ctx,q_proj);
   auto* conv_in=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,kernel,channels,1);auto* ci=(float*)conv_in->data;auto* qp=(float*)q_proj->data;
   for(int c=0;c<channels;++c){for(int j=0;j<kernel-1;++j)ci[c*kernel+j]=history[j*channels+c];ci[c*kernel+kernel-1]=qp[c];}
   for(int j=0;j+1<kernel-1;++j)for(int c=0;c<channels;++c)history[j*channels+c]=history[(j+1)*channels+c];if(kernel>1)for(int c=0;c<channels;++c)history[(kernel-2)*channels+c]=qp[c];
   auto* co=ggml_silu(ctx,ggml_ssm_conv(ctx,conv_in,weight(kernel,channels,conv)));
   auto* q=ggml_reshape_4d(ctx,ggml_view_1d(ctx,co,d*kh,0),d,kh,1,1);auto* k=ggml_reshape_4d(ctx,ggml_view_1d(ctx,co,d*kh,d*kh*sizeof(float)),d,kh,1,1);auto* v=ggml_reshape_4d(ctx,ggml_view_1d(ctx,co,val,2*d*kh*sizeof(float)),d,vh,1,1);
   q=ggml_scale(ctx,ggml_rms_norm(ctx,q,eps/d),1.f/std::sqrt(float(d)));k=ggml_scale(ctx,ggml_rms_norm(ctx,k,eps/d),1.f/std::sqrt(float(d)));
   auto* beta=ggml_reshape_4d(ctx,ggml_sigmoid(ctx,ggml_mul_mat(ctx,weight(width,vh,b),x)),1,vh,1,1);
   auto* gate=ggml_mul(ctx,ggml_softplus(ctx,ggml_add(ctx,ggml_mul_mat(ctx,weight(width,vh,a),x),vector(dt))),vector(aw));gate=ggml_reshape_4d(ctx,gate,1,vh,1,1);
   auto* ss=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,d,d,vh,1);std::memcpy(ss->data,state.data(),state.size()*4);
   auto* gdn=ggml_gated_delta_net_ext(ctx,q,k,v,gate,beta,ss,nullptr,nullptr,nullptr,nullptr,false);
   auto* core=ggml_reshape_2d(ctx,ggml_view_1d(ctx,gdn,val,0),d,vh);auto* zt=ggml_reshape_2d(ctx,ggml_mul_mat(ctx,weight(width,val,z),x),d,vh);
   auto* normalized=ggml_mul(ctx,ggml_rms_norm(ctx,core,eps),vector(norm));auto* gated=ggml_mul(ctx,normalized,ggml_silu(ctx,zt));auto* final=ggml_mul_mat(ctx,weight(val,width,o),ggml_reshape_1d(ctx,gated,val));compute(ctx,final);
   for(int i=0;i<width;++i){double e=std::abs(out[i]-((float*)final->data)[i]);maxout=std::max(maxout,e);if(e>5e-5)throw std::runtime_error("mixer output mismatch");++checked;}
   auto snap=mix.snapshot();auto* rs=((float*)gdn->data)+val;for(std::size_t i=0;i<state.size();++i){double e=std::abs(snap.recurrent[i]-rs[i]);maxstate=std::max(maxstate,e);if(e>5e-5)throw std::runtime_error("mixer state mismatch");state[i]=rs[i];++checked;}ggml_free(ctx);
  }
 }
 std::cout<<"Qwen35 native mixer vs ggml values="<<checked<<" output_max="<<maxout<<" state_max="<<maxstate<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

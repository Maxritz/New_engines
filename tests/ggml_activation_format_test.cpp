#include "engine/quant.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
extern "C" {void ggml_cpu_init();void quantize_row_q8_0_ref(const float*,void*,std::int64_t);void quantize_row_q8_1_ref(const float*,void*,std::int64_t);void ggml_vec_dot_q5_1_q8_1_generic(int,float*,std::size_t,const void*,std::size_t,const void*,std::size_t,int);void quantize_row_q8_K_ref(const float*,void*,std::int64_t);void ggml_vec_dot_iq4_nl_q8_0_generic(int,float*,std::size_t,const void*,std::size_t,const void*,std::size_t,int);void ggml_vec_dot_q4_K_q8_K_generic(int,float*,std::size_t,const void*,std::size_t,const void*,std::size_t,int);}
int main(){using namespace engine::cpu;ggml_cpu_init();std::mt19937 rng(207);for(int kind=0;kind<3;++kind)for(int trial=0;trial<300;++trial){
 const int cols=kind==1?512:288;std::vector<float>x(cols);for(auto&v:x)v=trial==0?0.f:float(int(rng()%20001)-10000)/1177.f;if(trial%3==0 && trial)x[0]=-100.f;if(trial%3==1 && trial)x[0]=100.f;
 auto out=kind==2?pack_ggml_q8_1_activations(x.data(),1,cols):pack_ggml_q8_activations(x.data(),1,cols,kind==1);const int bytes=kind==1?292:kind==2?36:34,group=kind==1?256:32;std::vector<std::uint32_t> words((cols/group*bytes+3)/4);auto* raw=reinterpret_cast<std::uint8_t*>(words.data());if(kind==1)quantize_row_q8_K_ref(x.data(),raw,cols);else if(kind==2)quantize_row_q8_1_ref(x.data(),raw,cols);else quantize_row_q8_0_ref(x.data(),raw,cols);
 for(int b=0;b<cols/32;++b){auto* p=raw+(b/(group/32))*bytes;float scale;if(kind==1)std::memcpy(&scale,p,4);else scale=fp16_to_fp32(p);if(out[b].scale!=scale)throw std::runtime_error("scale mismatch");int sum=0;for(int j=0;j<32;++j){std::int8_t q;std::memcpy(&q,p+(kind==1?4+(b%8)*32:kind==2?4:2)+j,1);if(q!=out[b].values[j]){std::cerr<<"value mismatch kind="<<kind<<" trial="<<trial<<"\n";return 1;}sum+=q;}if(sum!=out[b].sum)throw std::runtime_error("sum mismatch");if(kind==2 && out[b].affine_sum!=fp16_to_fp32(p+2))throw std::runtime_error("q8_1 sum mismatch");}
 const int type=kind==1?12:kind==2?7:20,wb=kind==1?144:kind==2?24:18;std::vector<std::uint8_t>w(cols/group*wb);for(auto&v:w)v=std::uint8_t(rng());for(int b=0;b<cols/group;++b){w[b*wb]=0;w[b*wb+1]=0x38;if(kind!=0){w[b*wb+2]=0;w[b*wb+3]=0x34;}}
 float actual=0,expect=0;if(!gemm_q8_activations(type,w.data(),out.data(),&actual,1,cols,1))return 1;(kind==1?ggml_vec_dot_q4_K_q8_K_generic:kind==2?ggml_vec_dot_q5_1_q8_1_generic:ggml_vec_dot_iq4_nl_q8_0_generic)(cols,&expect,0,w.data(),0,raw,0,1);if(std::abs(actual-expect)>0.005f+std::abs(expect)*2e-5f){std::cerr<<"dot mismatch "<<actual<<" "<<expect<<"\n";return 1;}
 }
 // Exercise -128 with unsigned Q4_K codes, where signed-multiply trick is safe.
 std::vector<std::uint8_t>w(144,0xff);w[0]=0;w[1]=0x3c;w[2]=w[3]=0;std::vector<Q8ActivationBlock> q(8);for(auto&b:q){b.scale=1;b.sum=-4096;b.affine_sum=-4096;std::fill_n(b.values,32,std::int8_t(-128));}float y=0;gemm_q8_activations(12,w.data(),q.data(),&y,1,256,1);if(y!=float(-128*15*63*256))throw std::runtime_error("-128 dot mismatch");float cached=0;if(!gemm_q8_activations(12,w.data(),q.data(),&cached,1,256,1,true)||cached!=y)throw std::runtime_error("cached -128 mismatch");
 std::cout<<"ggml Q8_0/Q8_1/Q8_K packing and dot checks passed\n";
}

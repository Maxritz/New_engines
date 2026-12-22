#include "engine/ops.h"
#include <vector>
#include <chrono>
#include <iostream>
int main(){for(size_t n:{64u,256u})for(size_t dim:{48u,64u,128u}){size_t pre=32,len=n+pre;std::vector<float> q(n*dim),k(len*dim),v(len*dim),out(n*dim);std::vector<double>s(4*(dim+2)+32);for(size_t i=0;i<q.size();i++)q[i]=float(int(i%37)-18)/18;for(size_t i=0;i<k.size();i++){k[i]=float(int(i%41)-20)/20;v[i]=float(int(i%43)-21)/21;}for(int it=0;it<4;it++){auto a=std::chrono::steady_clock::now();for(int j=0;j<3;j++)if(!engine::cpu::attention_tiled_causal(q.data(),k.data(),v.data(),out.data(),s.data(),n,pre,dim,dim,dim))return 1;auto b=std::chrono::steady_clock::now();if(it)std::cout<<n<<' '<<dim<<' '<<std::chrono::duration<double,std::milli>(b-a).count()/3<<' '<<out[dim-1]<<'\n';}}}

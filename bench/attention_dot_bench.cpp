#include "engine/ops.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>
static void scalar(const float*q,const float*k,const float*v,float*out,double* scores,size_t n,size_t width,size_t stride){
 double mx=-std::numeric_limits<double>::infinity();for(size_t t=0;t<n;++t){double s=0;for(size_t d=0;d<width;++d)s+=double(q[d])*k[t*stride+d];scores[t]=s/std::sqrt(double(width));mx=std::max(mx,scores[t]);}
 double den=0;for(size_t t=0;t<n;++t){scores[t]=std::exp(scores[t]-mx);den+=scores[t];}auto sums=scores+n;std::fill_n(sums,width,0.0);for(size_t t=0;t<n;++t)for(size_t d=0;d<width;++d)sums[d]+=scores[t]*v[t*stride+d];for(size_t d=0;d<width;++d)out[d]=float(sums[d]/den);
}
int main(){for(size_t n:{size_t(32),size_t(128)}){const size_t width=48,stride=288;std::vector<float>q(n*stride),k(n*stride),v(n*stride),out(n*stride),ref;std::vector<double> scratch(n+width);
 for(size_t i=0;i<n*stride;++i){q[i]=std::sin(i*.13f);k[i]=std::cos(i*.17f);v[i]=std::sin(i*.11f);}
 auto run=[&](int mode){for(size_t i=0;i<n;++i){if(mode)engine::cpu::attention_strided(q.data()+i*stride,k.data(),v.data(),out.data()+i*stride,scratch.data(),i+1,width,stride);else scalar(q.data()+i*stride,k.data(),v.data(),out.data()+i*stride,scratch.data(),i+1,width,stride);}};
 run(0);ref=out;run(1);double e=0;for(size_t i=0;i<out.size();++i)e=std::max(e,std::abs(double(out[i])-ref[i]));std::vector<double>times[2];double checksum[2]={};
 for(int i=0;i<3;++i){run(0);run(1);}for(int r=0;r<15;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto a=std::chrono::steady_clock::now();for(int t=0;t<5;++t)run(mode);auto b=std::chrono::steady_clock::now();times[mode].push_back(std::chrono::duration<double,std::milli>(b-a).count()/5);checksum[mode]+=out[r*stride];}
 for(int m=0;m<2;++m){auto s=times[m];std::sort(s.begin(),s.end());std::cout<<"query="<<n<<" mode="<<(m?"avx":"scalar")<<" median_ms="<<s[7]<<" samples=";for(auto t:times[m])std::cout<<t<<',';std::cout<<" max_abs="<<e<<" checksum="<<checksum[m]<<'\n';}
}}

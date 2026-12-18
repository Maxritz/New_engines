#include "engine/loopres.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
static void check(bool b){if(!b)throw std::runtime_error("LoopRes read test failed");}
int main(){try{
 using engine::cpu::loopres_read;
 float sources[]={1,2, 3,4, -1,0},keys[]={0,0, 1,0, -1,0},lq[]={0,0},cq[]={0,0},norm[]={1,1},out[]={99,99};double scratch[5];
 check(loopres_read(sources,keys,lq,cq,norm,out,scratch,3,2,1e-5f));check(std::abs(out[0]-1.0f)<1e-6 && std::abs(out[1]-2.0f)<1e-6);
 lq[0]=1000;check(loopres_read(sources,keys,lq,cq,norm,out,scratch,3,2,1e-5f));check(out[0]==3 && out[1]==4);
 lq[0]=.3f;cq[0]=.7f;cq[1]=-.2f;norm[1]=1.3f;
 double score[3],sum=0,ref[2]={};for(int i=0;i<3;++i){double sq=0,dot=0,bias=0;for(int j=0;j<2;++j){double x=sources[i*2+j];sq+=x*x;dot+=x*norm[j]*cq[j];bias+=double(keys[i*2+j])*lq[j];}score[i]=bias+dot/std::sqrt(sq/2+double(1e-5f));}
 double peak=*std::max_element(score,score+3);for(auto& s:score){s=std::exp(s-peak);sum+=s;}for(int i=0;i<3;++i)for(int j=0;j<2;++j)ref[j]+=score[i]*sources[i*2+j]/sum;
 check(loopres_read(sources,keys,lq,cq,norm,out,scratch,3,2,1e-5f));for(int j=0;j<2;++j)check(std::abs(out[j]-ref[j])<1e-6);
 // Independent two-pass reference across non-aligned widths and source counts.
 std::mt19937 rng(42);std::uniform_real_distribution<float> random(-3.f,3.f);
 for(std::size_t n:{std::size_t(1),std::size_t(2),std::size_t(7),std::size_t(17)})
  for(std::size_t d:{std::size_t(1),std::size_t(3),std::size_t(32),std::size_t(97)}){
   std::vector<float> src(n*d),sk(n*d),l(d),q(d),w(d),actual(d);std::vector<double> work(n+d),prob(n),expected(d);
   for(auto* v:{&src,&sk,&l,&q,&w})for(auto& z:*v)z=random(rng);
   for(std::size_t i=0;i<n;++i){double rms=0,c=0,b=0;for(std::size_t j=0;j<d;++j){double z=src[i*d+j];rms+=z*z;c+=z*double(q[j])*w[j];b+=double(sk[i*d+j])*l[j];}prob[i]=c/std::sqrt(rms/d+double(1e-5f))+b;}
   double m=*std::max_element(prob.begin(),prob.end()),denom=0;for(auto& z:prob){z=std::exp(z-m);denom+=z;}
   for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<d;++j)expected[j]+=prob[i]/denom*src[i*d+j];
   check(loopres_read(src.data(),sk.data(),l.data(),q.data(),w.data(),actual.data(),work.data(),n,d,1e-5f));
   for(std::size_t j=0;j<d;++j)check(std::abs(actual[j]-expected[j])<1e-5);
  }
 out[0]=99;out[1]=98;check(!loopres_read(sources,keys,lq,cq,norm,out,scratch,0,2,1e-5f));check(!loopres_read(sources,keys,lq,cq,norm,out,scratch,3,2,0));check(!loopres_read(sources,keys,lq,cq,norm,out,scratch,std::numeric_limits<std::size_t>::max(),2,1e-5f));
 sources[2]=std::numeric_limits<float>::quiet_NaN();check(!loopres_read(sources,keys,lq,cq,norm,out,scratch,3,2,1e-5f));check(out[0]==99 && out[1]==98);
 std::cout<<"LoopRes scalar read tests passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}return 0;}

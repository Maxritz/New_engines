#include "engine/speculative.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using engine::cpu::speculative_sample_decision;
static void check(bool b){if(!b)throw std::runtime_error("sampling check failed");}
static engine::cpu::SpeculativeDecision scalar_logits_reference(const std::vector<float>& z,const std::vector<double>& q,int token,double au,double ru){
 float max=-std::numeric_limits<float>::infinity();for(float x:z)max=std::max(max,x);double qs=0,sum=0;for(double v:q)qs+=v;for(float x:z)sum+=std::exp(double(x)-double(max));
 if(au*(q[token]/qs)*sum<std::exp(double(z[token])-double(max)))return {true,token};
 std::vector<double> w(z.size());double total=0;for(std::size_t i=0;i<z.size();++i){w[i]=std::max(0.0,std::exp(double(z[i])-double(max))/sum-q[i]/qs);total+=w[i];}
 double threshold=ru*total,c=0;int last=-1;for(std::size_t i=0;i<w.size();++i)if(w[i]>0){last=int(i);c+=w[i];if(threshold<c)return {false,last};}if(last<0)throw std::runtime_error("empty residual");return {false,last};
}
int main(){try{
 const std::vector<double> p{0.1,0.3,0.6},q{0.6,0.3,0.1};
 check(speculative_sample_decision(p,q,0,0.0,0.1).accepted);
 auto reject=speculative_sample_decision(p,q,0,0.99,0.1);check(!reject.accepted && reject.token==2);
 check(speculative_sample_decision(p,p,2,0.9999,0.0).accepted);
 bool bad=false;try{speculative_sample_decision(p,{0,0.4,0.6},0,0.5,0.5);}catch(const std::invalid_argument&){bad=true;}check(bad);
 bad=false;try{speculative_sample_decision(p,q,0,1.0,0.5);}catch(const std::invalid_argument&){bad=true;}check(bad);
 bad=false;try{speculative_sample_decision(p,{0.7,0.3,0.1},0,0.5,0.5);}catch(const std::invalid_argument&){bad=true;}check(bad);
 bad=false;try{speculative_sample_decision(p,{0.6,0.3,std::numeric_limits<double>::quiet_NaN()},0,0.5,0.5);}catch(const std::invalid_argument&){bad=true;}check(bad);
 std::mt19937_64 rng(1702);std::uniform_real_distribution<double> u(0.0,1.0);constexpr int count=250000;int hist[3]={};
 for(int i=0;i<count;++i){double draw=u(rng);int token=draw<q[0]?0:draw<q[0]+q[1]?1:2;auto r=speculative_sample_decision(p,q,token,u(rng),u(rng));++hist[r.token];}
 for(int i=0;i<3;++i)check(std::abs(double(hist[i])/count-p[i])<0.004);
 // Compare the logit fast path with the normalized-probability reference
 // over varied shapes, proposal distributions, uniforms and large offsets.
 std::uniform_real_distribution<double> z(-15,15);int comparisons=0;
 for(int trial=0;trial<20000;++trial){const int n=1+int(rng()%65);std::vector<float> logits(n);std::vector<double> pp(n),qq(n);double ps=0,qs=0;float mx=-std::numeric_limits<float>::infinity();
  for(int i=0;i<n;++i){logits[i]=float(z(rng)+(trial%3==0?1000:0));mx=std::max(mx,logits[i]);qq[i]=std::exp(z(rng));qs+=qq[i];}
  for(int i=0;i<n;++i){pp[i]=std::exp(double(logits[i])-mx);ps+=pp[i];qq[i]/=qs;}
  for(auto& x:pp)x/=ps;double draw=u(rng);int token=0;double cumulative=qq[0];while(token+1<n && draw>=cumulative)cumulative+=qq[++token];
  double accept=u(rng),replacement=u(rng);auto old=speculative_sample_decision(pp,qq,token,accept,replacement);auto now=engine::cpu::speculative_sample_logits_decision(logits,qq,token,accept,replacement);
  check(old.accepted==now.accepted && old.token==now.token);++comparisons;
 }
 // Exact ordered scalar baseline versus runtime max dispatch, including
 // uniforms immediately around the acceptance boundary and awkward tails.
 int scalar_checks=0;for(int trial=0;trial<4000;++trial){const int n=1+int(rng()%129);std::vector<float> zz(n);std::vector<double> qq(n);double qs=0;float maximum=-std::numeric_limits<float>::infinity();for(int j=0;j<n;++j){zz[j]=float(z(rng));qq[j]=std::exp(z(rng));qs+=qq[j];maximum=std::max(maximum,zz[j]);}for(auto&v:qq)v/=qs;double sum=0;for(float x:zz)sum+=std::exp(double(x)-maximum);int token=rng()%n;double bound=std::min(1.,std::exp(double(zz[token])-maximum)/(sum*qq[token]));
  for(double a:{0.,std::nextafter(bound,0.),std::min(std::nextafter(bound,1.),std::nextafter(1.,0.))}){auto ref=scalar_logits_reference(zz,qq,token,a,0.27);auto out=engine::cpu::speculative_sample_logits_decision(zz,qq,token,a,0.27);check(ref.accepted==out.accepted && ref.token==out.token);++scalar_checks;}}
 std::cout<<"scalar_dispatch_comparisons="<<scalar_checks<<" PASS\n";
 bad=false;try{engine::cpu::speculative_sample_logits_decision({0,std::numeric_limits<float>::infinity()},{0.5,0.5},0,0.5,0.5);}catch(const std::invalid_argument&){bad=true;}check(bad);
 check(engine::cpu::speculative_sample_logits_decision({1000,1000},{0.5,0.5},1,0.9999,0.5).accepted);
 std::cout<<"logit_reference_comparisons="<<comparisons<<" PASS\n";
 std::cout<<"samples="<<count<<" frequencies="<<double(hist[0])/count<<','<<double(hist[1])/count<<','<<double(hist[2])/count<<" target=0.1,0.3,0.6 PASS\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

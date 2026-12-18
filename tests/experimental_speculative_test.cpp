#include "engine/experimental_speculative.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
static void check(bool ok){if(!ok)throw std::runtime_error("experimental speculative test failed");}
int main(){try{
 std::mt19937_64 rng(895);std::uniform_real_distribution<double> uniform(0,1);int comparisons=0,mismatches=0,approximations=0;
 for(std::size_t n:{7u,8u,9u,31u,32u,33u,257u}){
  std::vector<float> logits(n);std::vector<double> q(n);double sum=0;float maximum=-std::numeric_limits<float>::infinity();
  for(std::size_t i=0;i<n;++i){logits[i]=float(int(rng()%1400)-700)/100.f;maximum=std::max(maximum,logits[i]);q[i]=std::exp(double(int(rng()%600)-300)/100.);sum+=q[i];}for(auto&v:q)v/=sum;
  std::vector<std::size_t> h0(n),h1(n);for(int trial=0;trial<4000;++trial){auto token=std::int32_t(rng()%n);double a=uniform(rng),u=uniform(rng);auto ref=speculative_sample_logits_decision(logits,q,token,a,u);auto got=experimental_speculative_logits_decision(logits,q,token,a,u);
   check(got.decision.accepted==ref.accepted);if(!got.decision.accepted){check(got.residual_mass>0 && got.decision.token>=0 && std::size_t(got.decision.token)<n);++h0[ref.token];++h1[got.decision.token];}
   if(got.decision.token!=ref.token)++mismatches;if(got.approximate_residual)++approximations;++comparisons;
  }
  double empirical_tv=0;for(std::size_t i=0;i<n;++i)empirical_tv+=std::abs(double(h0[i])-double(h1[i]));empirical_tv/=8000;check(empirical_tv<0.01);
 }
 // Recover every CDF boundary by bisection, then compare the full
 // approximate residual distribution to the scalar reference (not merely
 // matching a handful of seeded draws).
 double max_tv=0;
 for(std::size_t n:{33u,257u})for(int mode=0;mode<2;++mode){
  std::vector<float> z(n);std::vector<double> q(n,1.0/n),w(n);float mx=-std::numeric_limits<float>::infinity();for(auto&v:z){v=float(int(rng()%1200)-600)/100;mx=std::max(mx,v);}
  double sum=0;for(float x:z)sum+=std::exp(double(x)-mx);if(mode){double qs=0;for(std::size_t i=0;i<n;++i){q[i]=0.999*std::exp(double(z[i])-mx)/sum+0.001/double(n);qs+=q[i];}for(auto&v:q)v/=qs;}
  double mass=0;for(std::size_t i=0;i<n;++i){w[i]=std::max(0.,std::exp(double(z[i])-mx)/sum-q[i]);mass+=w[i];}
  auto token=std::int32_t(std::min_element(z.begin(),z.end())-z.begin());double previous=0,tv=0;
  for(std::size_t i=0;i<n;++i){double boundary=1;if(i+1<n){double lo=0,hi=1;for(int b=0;b<40;++b){double mid=(lo+hi)/2;auto r=experimental_speculative_logits_decision(z,q,token,std::nextafter(1.,0.),mid);check(!r.decision.accepted);if(std::size_t(r.decision.token)<=i)lo=mid;else hi=mid;}boundary=(lo+hi)/2;}
   tv+=std::abs((boundary-previous)-w[i]/mass);previous=boundary;
  }
  tv*=0.5;max_tv=std::max(max_tv,tv);check(tv<0.001);
 }
 std::cout<<"cdf_reconstruction_max_tv="<<max_tv<<" vocab=33,257 q=uniform,near_target\n";
 // Near-identical distributions must use FP64 scalar fallback, including the
 // high-sensitivity region where the supplied report warns about error.
 {std::vector<float> z(33,0);std::vector<double> q(33,1.0/33);q[0]+=1e-7;q[1]-=1e-7;
  auto u=std::nextafter(1.0,0.0);auto got=experimental_speculative_logits_decision(z,q,0,u,0.2);auto ref=speculative_sample_logits_decision(z,q,0,u,0.2);
  check(!got.decision.accepted && !got.approximate_residual && got.decision.token==ref.token && got.residual_mass<1e-4);
 }
 // A near-target distribution with ~1e-3 residual must take the more
 // conservative fallback selected after the large-vocabulary stress result.
 {std::vector<float> z(257);std::vector<double> q(257);for(std::size_t i=0;i<z.size();++i)z[i]=float(i%29)*0.3f;float m=*std::max_element(z.begin(),z.end());double sum=0;for(float x:z)sum+=std::exp(double(x)-m);double qs=0;for(std::size_t i=0;i<z.size();++i){q[i]=0.999*std::exp(double(z[i])-m)/sum+0.001/z.size();qs+=q[i];}for(auto&v:q)v/=qs;
  auto token=std::min_element(z.begin(),z.end())-z.begin();auto got=experimental_speculative_logits_decision(z,q,token,std::nextafter(1.0,0.0),0.42);check(!got.decision.accepted && !got.approximate_residual && got.residual_mass<1e-3);
 }
 // Extreme ranges, zero weights and uniform boundaries.
 {std::vector<float> z(9,-1000);z[0]=0;std::vector<double> q(9,0);q[1]=1;
  for(double u:{0.,std::nextafter(0.,1.),std::nextafter(1.,0.)}){auto got=experimental_speculative_logits_decision(z,q,1,0.5,u);check(!got.decision.accepted && got.decision.token==0);}}
 bool failed=false;try{experimental_speculative_logits_decision({0},{1},0,1,0);}catch(const std::invalid_argument&){failed=true;}check(failed);
 failed=false;try{experimental_speculative_logits_decision({std::numeric_limits<float>::infinity()},{1},0,0,0);}catch(const std::invalid_argument&){failed=true;}check(failed);
 failed=false;try{experimental_speculative_logits_decision({0,0},{1,0},1,0,0);}catch(const std::invalid_argument&){failed=true;}check(failed);
 std::cout<<"comparisons="<<comparisons<<" same_uniform_token_mismatches="<<mismatches<<" approximate_rejections="<<approximations<<" near_zero_fallback=PASS boundary=PASS\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

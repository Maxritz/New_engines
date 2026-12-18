// Reproducible large-vocabulary same-uniform/relative-mass diagnostic.
#include "engine/experimental_speculative.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace engine::cpu;
int main(){std::mt19937 gen(991);std::normal_distribution<float> dist(0,4);std::mt19937_64 rng(736);std::uniform_real_distribution<double> uniform(0,1);
 constexpr std::size_t n=151936;constexpr int draws=500;std::vector<float> z(n);for(auto&v:z)v=dist(gen);float mx=*std::max_element(z.begin(),z.end());std::vector<double> p(n),q(n);double sum=0;for(std::size_t i=0;i<n;++i){p[i]=std::exp(double(z[i])-mx);sum+=p[i];}for(auto&v:p)v/=sum;
 for(int mode=0;mode<3;++mode){auto token=std::size_t(std::min_element(p.begin(),p.end())-p.begin());double qsum=0;
  for(std::size_t i=0;i<n;++i){q[i]=mode==0?1./n:mode==1?(i==token?1.:0.):0.999*p[i]+0.001/n;qsum+=q[i];}for(auto&v:q)v/=qsum;
  double true_mass=0;for(std::size_t i=0;i<n;++i)true_mass+=std::max(0.,p[i]-q[i]);int mismatches=0,approx=0;double measured_mass=0;
  for(int i=0;i<draws;++i){double u=uniform(rng);auto a=speculative_sample_logits_decision(z,q,token,std::nextafter(1.,0.),u);auto b=experimental_speculative_logits_decision(z,q,token,std::nextafter(1.,0.),u);if(a.accepted||b.decision.accepted){std::cerr<<"expected rejection\n";return 1;}mismatches+=a.token!=b.decision.token;approx+=b.approximate_residual;measured_mass=b.residual_mass;}
  std::cout<<"vocab="<<n<<" proposal="<<(mode==0?"uniform":mode==1?"one_hot":"near_target")<<" draws="<<draws<<" mismatches="<<mismatches<<" approximate="<<approx<<" exact_mass="<<true_mass<<" measured_mass="<<measured_mass<<" relative_mass_error="<<std::abs(measured_mass-true_mass)/true_mass<<'\n';
 }
}

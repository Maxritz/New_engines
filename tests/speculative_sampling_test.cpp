#include "engine/speculative.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using engine::cpu::speculative_sample_decision;
static void check(bool b){if(!b)throw std::runtime_error("sampling check failed");}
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
 std::cout<<"samples="<<count<<" frequencies="<<double(hist[0])/count<<','<<double(hist[1])/count<<','<<double(hist[2])/count<<" target=0.1,0.3,0.6 PASS\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

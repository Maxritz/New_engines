#include "engine/ops.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
int main() {
    using namespace engine::cpu;using Clock=std::chrono::steady_clock;
    constexpr std::size_t width=48,stride=288,rounds=7,iters=3;
    for(const auto shape: {std::pair<std::size_t,std::size_t>{32,0},{128,0},{128,128},{256,0},{512,0},{1024,0}}) {
        const auto n=shape.first,prefix=shape.second,len=n+prefix;
        std::vector<float> q(n*stride),k(len*stride),v(len*stride),out(n*stride),reference(n*stride);
        std::vector<double> tiled_scratch(4*(width+2)+32),ref_scratch(len+width);
        for(std::size_t t=0;t<n;++t)for(std::size_t d=0;d<width;++d)q[t*stride+d]=std::sin(float(t*width+d)*.13f);
        for(std::size_t t=0;t<len;++t)for(std::size_t d=0;d<width;++d){k[t*stride+d]=std::cos(float(t*width+d)*.17f);v[t*stride+d]=std::sin(float(t*width+d)*.11f);}
        auto one=[&](int which){if(which){if(!attention_tiled_causal(q.data(),k.data(),v.data(),out.data(),tiled_scratch.data(),n,prefix,width,stride,stride))throw 1;}
            else for(std::size_t t=0;t<n;++t)if(!attention_strided(q.data()+t*stride,k.data(),v.data(),out.data()+t*stride,ref_scratch.data(),prefix+t+1,width,stride))throw 1;};
        one(0);reference=out;one(1);double err=0;for(std::size_t t=0;t<n;++t)for(std::size_t d=0;d<width;++d)err=std::max(err,double(std::abs(out[t*stride+d]-reference[t*stride+d])));
        if(err>2e-6){std::cerr<<"attention mismatch "<<err<<'\n';return 1;}
        std::vector<double> times[2];double sum=0;
        for(std::size_t r=0;r<rounds;++r)for(int j=0;j<2;++j){int which=(r+j)%2;auto a=Clock::now();for(std::size_t it=0;it<iters;++it)one(which);auto b=Clock::now();times[which].push_back(std::chrono::duration<double,std::milli>(b-a).count()/iters);sum+=out[(r%n)*stride];}
        for(int which=0;which<2;++which){auto sorted=times[which];std::sort(sorted.begin(),sorted.end());std::cout<<"mode="<<(which?"tiled-online":"per-query")<<" query="<<n<<" prefix="<<prefix<<" width="<<width<<" median_ms="<<sorted[rounds/2]<<" samples_ms=";for(auto t:times[which])std::cout<<t<<',';std::cout<<" max_abs="<<err<<" checksum="<<sum<<'\n';}
    }
}

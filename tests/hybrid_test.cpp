#include "engine/hybrid.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using engine::cpu::HybridState;
#define check(x) do { if(!(x)) throw std::runtime_error("hybrid state test failed at line " + std::to_string(__LINE__)); } while(0)
int main(){try{
    constexpr std::size_t d=3,kh=1,vh=2,c=4,k=3;
    HybridState a(d,kh,vh,c,k),b(d,kh,vh,c,k);std::vector<float> q(d,.2f),key(d,.3f),v(vh*d,.4f),g(vh,-.1f),beta(vh,.6f),w(c*k),in(c),out(c),result(vh*d);
    for(std::size_t i=0;i<w.size();++i)w[i]=float(i+1)/10;
    std::vector<HybridState::Snapshot> checkpoints;checkpoints.push_back(a.snapshot());
    for(int t=0;t<6;++t){for(std::size_t j=0;j<c;++j)in[j]=float(t*10+j);a.convolution_step(in.data(),w.data(),out.data());
        for(std::size_t j=0;j<c;++j){float expect=in[j]*w[j*k+2];if(t>=1)expect+=float((t-1)*10+j)*w[j*k+1];if(t>=2)expect+=float((t-2)*10+j)*w[j*k];check(std::abs(out[j]-expect)<3e-5f);}
        a.delta_step(q.data(),key.data(),v.data(),g.data(),beta.data(),result.data());checkpoints.push_back(a.snapshot());check(a.position()==std::size_t(t+1));}
    // Restore every accepted prefix and compare the next transition, including convolution.
    for(std::size_t n=0;n<6;++n){b.restore(checkpoints[n]);for(std::size_t j=0;j<c;++j)in[j]=float(n*10+j);b.convolution_step(in.data(),w.data(),out.data());b.delta_step(q.data(),key.data(),v.data(),g.data(),beta.data(),result.data());auto got=b.snapshot();check(got.convolution==checkpoints[n+1].convolution && got.recurrent==checkpoints[n+1].recurrent && got.position==n+1);}
    // Workspace contents from an unrelated path must never affect a restored state.
    { HybridState reused(d,kh,vh,c,k),fresh(d,kh,vh,c,k);reused.restore(checkpoints[3]);fresh.restore(checkpoints[3]);
      std::vector<float> first(vh*d),second(vh*d),other(vh*d,-2.75f);
      reused.delta_step(q.data(),key.data(),other.data(),g.data(),beta.data(),first.data());
      reused.restore(checkpoints[3]);
      reused.delta_step(q.data(),key.data(),v.data(),g.data(),beta.data(),first.data());
      fresh.delta_step(q.data(),key.data(),v.data(),g.data(),beta.data(),second.data());
      check(first==second && reused.snapshot().recurrent==fresh.snapshot().recurrent);
      reused.reset();fresh.reset();
      reused.delta_step(q.data(),key.data(),other.data(),g.data(),beta.data(),first.data());reused.reset();
      reused.delta_step(q.data(),key.data(),v.data(),g.data(),beta.data(),first.data());
      fresh.delta_step(q.data(),key.data(),v.data(),g.data(),beta.data(),second.data());
      check(first==second && reused.snapshot().recurrent==fresh.snapshot().recurrent);
    }
    auto before=b.snapshot();auto bad=before;bad.recurrent.pop_back();bool threw=false;try{b.restore(bad);}catch(const std::invalid_argument&){threw=true;}check(threw&&b.snapshot().recurrent==before.recurrent&&b.position()==before.position);
    threw=false;try{HybridState impossible(std::numeric_limits<std::size_t>::max(),1,2,1,1);}catch(const std::overflow_error&){threw=true;}check(threw);
    threw=false;try{HybridState invalid(3,2,3,4,3);}catch(const std::invalid_argument&){threw=true;}check(threw);
    a.reset();auto zero=a.snapshot();check(!a.position() && std::all_of(zero.recurrent.begin(),zero.recurrent.end(),[](float x){return x==0;}) && std::all_of(zero.convolution.begin(),zero.convolution.end(),[](float x){return x==0;}));
    std::cout<<"hybrid recurrent state tests passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

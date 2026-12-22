#include "engine/qwen35_mixer.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using engine::cpu::Matrix;using engine::cpu::Qwen35LinearMixer;
static void check(bool v){if(!v)throw std::runtime_error("Qwen35 mixer test failed");}
static std::vector<float> weights(std::size_t n,int salt){std::vector<float> v(n);for(std::size_t i=0;i<n;++i)v[i]=float(int((i*17+salt*13)%37)-18)/47;return v;}
static Matrix matrix(std::size_t cols,std::size_t rows,const std::vector<float>& values){engine::gguf::Tensor d{};d.type=0;d.dimensions={cols,rows};d.byte_size=values.size()*4;std::vector<std::uint8_t> bytes(d.byte_size);std::memcpy(bytes.data(),values.data(),bytes.size());return Matrix({d,std::move(bytes)});}
static std::vector<double> project(const std::vector<float>& w,const std::vector<float>& x,std::size_t rows){std::vector<double> y(rows);for(std::size_t r=0;r<rows;++r)for(std::size_t c=0;c<x.size();++c)y[r]+=double(w[r*x.size()+c])*x[c];return y;}
static double sig(double x){return 1/(1+std::exp(-x));}
int main(){try{
    constexpr std::size_t width=3,d=4,kh=1,vh=2,kernel=3,channels=d*(kh*2+vh),val=d*vh;constexpr float eps=1e-5f;
    auto wq=weights(width*channels,1),wz=weights(width*val,2),wb=weights(width*vh,3),wa=weights(width*vh,4),wo=weights(val*width,5),wc=weights(channels*kernel,6),dt=weights(vh,7),a=weights(vh,8),norm=weights(d,9);
    Qwen35LinearMixer::Weights w{matrix(width,channels,wq),matrix(width,val,wz),matrix(width,vh,wb),matrix(width,vh,wa),matrix(val,width,wo),wc,dt,a,norm};
    Qwen35LinearMixer mixer(width,d,kh,vh,kernel,eps,std::move(w));std::vector<double> state(vh*d*d),history((kernel-1)*channels);
    std::vector<std::vector<float>> results;std::vector<engine::cpu::HybridState::Snapshot> snaps;snaps.push_back(mixer.snapshot());
    for(int t=0;t<6;++t){std::vector<float>x(width);for(std::size_t i=0;i<width;++i)x[i]=float(int(i*7+t*3)-6)/19;std::vector<float> got(width);mixer.step(x.data(),got.data());results.push_back(got);snaps.push_back(mixer.snapshot());
        auto qkv=project(wq,x,channels),z=project(wz,x,val),beta=project(wb,x,vh),alpha=project(wa,x,vh);std::vector<double> conv(channels),core(val),gated(val);
        for(std::size_t c=0;c<channels;++c){double sum=qkv[c]*wc[c*kernel+kernel-1];for(std::size_t j=0;j<kernel-1;++j)sum+=history[j*channels+c]*wc[c*kernel+j];conv[c]=sum*sig(sum);}
        for(std::size_t j=0;j+1<kernel-1;++j)for(std::size_t c=0;c<channels;++c)history[j*channels+c]=history[(j+1)*channels+c];for(std::size_t c=0;c<channels;++c)history[(kernel-2)*channels+c]=qkv[c];
        for(std::size_t part=0;part<2;++part)for(std::size_t h=0;h<kh;++h){auto at=part*d*kh+h*d;double sum=0;for(std::size_t i=0;i<d;++i)sum+=conv[at+i]*conv[at+i];for(std::size_t i=0;i<d;++i)conv[at+i]/=std::sqrt(sum+eps);}
        for(std::size_t h=0;h<vh;++h){double decay=std::exp(std::log1p(std::exp(alpha[h]+dt[h]))*a[h]),b=sig(beta[h]);for(std::size_t j=0;j<d;++j){double kv=0;for(std::size_t i=0;i<d;++i){state[(h*d+j)*d+i]*=decay;kv+=state[(h*d+j)*d+i]*conv[d*kh+(h%kh)*d+i];}double delta=(conv[2*d*kh+h*d+j]-kv)*b;double qsum=0;for(std::size_t i=0;i<d;++i){state[(h*d+j)*d+i]+=conv[d*kh+(h%kh)*d+i]*delta;qsum+=state[(h*d+j)*d+i]*conv[(h%kh)*d+i];}core[h*d+j]=qsum/std::sqrt(double(d));}
            double ss=0;for(std::size_t i=0;i<d;++i)ss+=core[h*d+i]*core[h*d+i];double scale=1/std::sqrt(ss/d+eps);for(std::size_t i=0;i<d;++i){auto ix=h*d+i;gated[ix]=core[ix]*scale*norm[i]*z[ix]*sig(z[ix]);}}
        for(std::size_t r=0;r<width;++r){double expected=0;for(std::size_t i=0;i<val;++i)expected+=wo[r*val+i]*gated[i];check(std::abs(got[r]-expected)<2e-5);}
    }
    for(int t=0;t<6;++t){mixer.restore(snaps[t]);std::vector<float>x(width),out(width);for(std::size_t i=0;i<width;++i)x[i]=float(int(i*7+t*3)-6)/19;mixer.step(x.data(),out.data());check(out==results[t]);}
    auto prior=mixer.snapshot();bool bad=false;try{mixer.step(nullptr,nullptr);}catch(const std::invalid_argument&){bad=true;}check(bad&&mixer.position()==prior.position&&mixer.snapshot().recurrent==prior.recurrent);std::vector<float> invalid(width,0),badout(width,42);invalid[0]=std::numeric_limits<float>::quiet_NaN();bad=false;try{mixer.step(invalid.data(),badout.data());}catch(const std::runtime_error&){bad=true;}check(bad&&mixer.position()==prior.position&&mixer.snapshot().recurrent==prior.recurrent&&badout[0]==42);
    mixer.reset();check(mixer.position()==0);
    std::cout<<"Qwen35 linear mixer native tests passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

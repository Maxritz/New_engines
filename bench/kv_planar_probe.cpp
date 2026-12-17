// Offline KV reconstruction/attention experiment on a single model layer/head.
// Planar4 is an independent MSE-stage implementation inspired by the cited
// PlanarQuant method, not an upstream kernel or a serving-cache implementation.
#include "engine/llama_model.h"
#include "engine/tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
struct Capture {std::vector<std::vector<float>> q,k,v;};
static void observe(void* ptr,const char* name,std::size_t layer,const float* x,std::size_t n){
 if(layer!=0)return;auto& s=*static_cast<Capture*>(ptr);std::string str(name);
 if(str=="Qcur")s.q.emplace_back(x,x+n);else if(str=="Kcur")s.k.emplace_back(x,x+n);else if(str=="Vcur")s.v.emplace_back(x,x+n);
}
// Lloyd-Max for standard normal, using exact Gaussian interval moments.
static std::vector<double> centroids(){std::vector<double> c(16);for(int i=0;i<16;++i)c[i]=-3.5+7.0*(i+0.5)/16;const double invsqrt2=1/std::sqrt(2.0),invroot2pi=1/std::sqrt(2*std::acos(-1.0));
 for(int it=0;it<200;++it){auto old=c;for(int i=0;i<16;++i){double a=i?(old[i-1]+old[i])/2:-10.5,b=i<15?(old[i]+old[i+1])/2:10.5;double mass=0.5*(std::erf(b*invsqrt2)-std::erf(a*invsqrt2));if(mass>1e-15)c[i]=invroot2pi*(std::exp(-a*a/2)-std::exp(-b*b/2))/mass;}}return c;}
static std::vector<float> reconstruct(const std::vector<float>& x,int mode,const std::vector<double>& c,const std::vector<double>& angle){std::vector<float> y(x.size());
 if(mode==0){
#if defined(__FLT16_MANT_DIG__)
  for(std::size_t i=0;i<x.size();++i)y[i]=float((_Float16)x[i]);return y;
#else
  throw std::runtime_error("probe requires compiler support for _Float16 conversion");
#endif
 }
 if(mode==1){for(std::size_t b=0;b<x.size();b+=32){auto e=std::min(x.size(),b+32);float m=0;for(auto j=b;j<e;++j)m=std::max(m,std::abs(x[j]));float s=m/127;if(!s)continue;for(auto j=b;j<e;++j)y[j]=float(std::clamp(std::lround(x[j]/s),-127l,127l))*s;}return y;}
 double norm=0;for(auto v:x)norm+=double(v)*v;norm=std::sqrt(norm);if(norm<1e-8)return y;const double scale=std::sqrt(double(x.size()));
 auto quant=[&](double v){int best=0;for(int j=1;j<16;++j)if(std::abs(v-c[j])<std::abs(v-c[best]))best=j;return c[best]/scale*norm;};
 for(std::size_t i=0;i<x.size();i+=2){double cs=std::cos(angle[i/2]),sn=std::sin(angle[i/2]);double a=x[i]/norm,b=(i+1<x.size()?x[i+1]/norm:0);double u=quant((cs*a-sn*b)*scale),v=quant((sn*a+cs*b)*scale);y[i]=float(cs*u+sn*v);if(i+1<x.size())y[i+1]=float(-sn*u+cs*v);}return y;}
static std::vector<double> attention(const std::vector<float>& q,const std::vector<std::vector<float>>& keys,const std::vector<std::vector<float>>& vals,std::size_t len,std::size_t d,std::size_t& best){std::vector<double> scores(len),out(d);double mx=-std::numeric_limits<double>::infinity();for(std::size_t t=0;t<len;++t){double s=0;for(std::size_t j=0;j<d;++j)s+=double(q[j])*keys[t][j];scores[t]=s/std::sqrt(double(d));mx=std::max(mx,scores[t]);}best=std::max_element(scores.begin(),scores.end())-scores.begin();double sum=0;for(auto& s:scores){s=std::exp(s-mx);sum+=s;}for(std::size_t t=0;t<len;++t)for(std::size_t j=0;j<d;++j)out[j]+=scores[t]/sum*vals[t][j];return out;}
int main(int argc,char** argv){try{
 if(argc!=3){std::cerr<<"usage: kv_planar_probe MODEL TEXT\n";return 2;}std::ifstream in(argv[2],std::ios::binary);if(!in)throw std::runtime_error("text missing");std::string text((std::istreambuf_iterator<char>(in)),{});if(text.size()<16000)throw std::runtime_error("text too short");auto tokenizer=engine::SpmTokenizer::from_gguf(argv[1]);auto ids=tokenizer.encode(text.substr(text.size()-16000,12000));if(ids.size()<1024)throw std::runtime_error("not enough tokens");
 engine::cpu::LlamaModel model(argv[1],1024,512ull<<20);model.set_threads(2);Capture cap;model.set_tensor_observer(observe,&cap);for(int t=0;t<1024;++t)model.decode(ids[t]);if(cap.k.size()!=1024 || cap.q.size()!=1024 || cap.v.size()!=1024)throw std::runtime_error("unexpected capture");
 const auto d=cap.k[0].size();if(d==0 || cap.v[0].size()!=d || cap.q[0].size()<d)throw std::runtime_error("unexpected head shape");auto c=centroids();std::mt19937 gen(42);std::uniform_real_distribution<double> dist(0,2*std::acos(-1.0));std::vector<double> angle((d+1)/2);for(auto& a:angle)a=dist(gen);
 std::cout<<"captured=1024 layer=0 head=0 d="<<d<<" seed=42 plaintext_window=12000\n";
 for(int mode=0;mode<3;++mode){std::vector<std::vector<float>> k,v;for(std::size_t t=0;t<1024;++t){k.push_back(reconstruct(cap.k[t],mode,c,angle));v.push_back(reconstruct(cap.v[t],mode,c,angle));}
  for(std::size_t n:{256u,512u,1024u}){std::size_t ia,ib;auto a=attention(cap.q[n-1],cap.k,cap.v,n,d,ia),b=attention(cap.q[n-1],k,v,n,d,ib);double ab=0,aa=0,bb=0,err=0;for(std::size_t j=0;j<d;++j){ab+=a[j]*b[j];aa+=a[j]*a[j];bb+=b[j]*b[j];err+=(a[j]-b[j])*(a[j]-b[j]);}std::cout<<"mode="<<(mode==0?"fp16":mode==1?"q8-block32":"planar4-mse")<<" context="<<n<<" attention_cos="<<(aa&&bb?ab/std::sqrt(aa*bb):0)<<" attention_rms="<<std::sqrt(err/d)<<" same_max_key="<<(ia==ib)<<" fp32_bytes="<<2*n*d*4<<" estimated_encoded_bytes="<<(mode==0?2*n*d*2:mode==1?2*n*(d+4*((d+31)/32)):2*n*((d+1)/2+4))<<"\n";}
 }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}return 0;}

#include "engine/ops.h"
#include "engine/thread_pool.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <algorithm>

static void check(bool ok) { if (!ok) throw std::runtime_error("CPU ops test failed"); }
static bool near(float a, float b, float tol=1e-5f) { return std::abs(a-b) < tol; }
int main() {
    using namespace engine::cpu;
    try {
        {float rot[]={1,2,3,4,99,100};check(rope_qwen35_text(rot,6,4,0,10000,1));check(rot[0]==1&&rot[4]==99&&rot[5]==100);check(!rope_qwen35_text(rot,6,3,1,10000,1));check(!rope_qwen35_text(nullptr,6,4,1,10000,1));}
        // Dense Sylvester oracle with signs and multiple transform blocks.
        for(std::size_t block : {1u,2u,4u,8u,16u}){const auto width=3*block;std::vector<float> input(width),got(width);std::vector<std::int32_t> signs(width);
            for(std::size_t i=0;i<width;++i){input[i]=float(int(i%9)-4)/5;signs[i]=i%3?-1:1;}got=input;
            check(prism_hadamard(got.data(),width,block,signs.data(),false));
            for(std::size_t base=0;base<width;base+=block)for(std::size_t r=0;r<block;++r){double want=0;for(std::size_t c=0;c<block;++c){auto bits=r&c;int parity=0;while(bits){parity^=int(bits&1);bits>>=1;}want+=(parity?-1:1)*double(signs[base+c])*input[base+c];}check(std::abs(got[base+r]-want/std::sqrt(double(block)))<2e-6);}
            check(prism_hadamard(got.data(),width,block,signs.data(),true));for(std::size_t i=0;i<width;++i)check(std::abs(got[i]-input[i])<2e-6);
            auto before=got;signs[width-1]=0;check(!prism_hadamard(got.data(),width,block,signs.data(),false)&&got==before);check(!prism_hadamard(got.data(),width,3,nullptr,false)&&got==before);
        }
        float x[] = {3,4}, w[] = {1,2}, out[] = {99,99};
        check(rms_norm(x,w,out,2,1e-5f));
        const float scale = 1 / std::sqrt(12.5f + 1e-5f);
        check(near(out[0],3*scale) && near(out[1],8*scale));
        check(!rms_norm(x,w,out,0,1e-5f) && !rms_norm(x,w,out,2,0));
        float rot[] = {1,0,0,1}; check(rope_interleaved(rot,4,0,10000));
        check(near(rot[0],1) && near(rot[3],1));
        check(rope_interleaved(rot,4,1,10000));
        check(near(rot[0],std::cos(1.f)) && near(rot[1],std::sin(1.f)) && near(rot[2],-std::sin(.01f)));
        check(!rope_interleaved(rot,3,1,10000));
        float gate[] = {0,100,-100}, up[] = {3,2,1}, v[3]; silu_multiply(gate,up,v,3);
        check(v[0]==0 && near(v[1],200) && std::isfinite(v[2]));
        KVCache kv(2,3); float k1[]={1,0}, k2[]={0,1}, a[]={2,4}, b[]={6,8};
        check(kv.append(k1,a) && kv.append(k2,b) && kv.size()==2);
        float q[]={1,0}; check(attention(q,kv.keys(),kv.values(),out,kv.size(),2));
        float prob = 1.f / (1.f + std::exp(-1.f/std::sqrt(2.f)));
        check(near(out[0],prob*2+(1-prob)*6) && near(out[1],prob*4+(1-prob)*8));
        // Compare direct strided cache access against an independently gathered reference.
        for(std::size_t len : {std::size_t(1),std::size_t(3),std::size_t(17)}) for(std::size_t dim : {std::size_t(2),std::size_t(7),std::size_t(48)}) {
            const auto stride=dim+5; std::vector<float> keys(len*stride),values(len*stride),dense_k(len*dim),dense_v(len*dim),query(dim),expected(dim),actual(dim);
            std::vector<double> scratch(len+dim);
            for(std::size_t i=0;i<dim;++i)query[i]=float(int((i*7)%23)-11)/9;
            for(std::size_t t=0;t<len;++t) for(std::size_t i=0;i<dim;++i){
                keys[t*stride+i]=dense_k[t*dim+i]=float(int((t*31+i*7)%41)-20)/17;
                values[t*stride+i]=dense_v[t*dim+i]=float(int((t*19+i*13)%43)-21)/19;
            }
            check(attention(query.data(),dense_k.data(),dense_v.data(),expected.data(),len,dim));
            check(attention_strided(query.data(),keys.data(),values.data(),actual.data(),scratch.data(),len,dim,stride));
            for(std::size_t i=0;i<dim;++i)check(near(expected[i],actual[i],1e-7f));
            actual[0]=42;check(!attention_strided(query.data(),keys.data(),values.data(),actual.data(),scratch.data(),len,dim,dim-1) && actual[0]==42);
            check(!attention_strided(query.data(),keys.data(),values.data(),actual.data(),scratch.data(),0,dim,stride));
            check(!attention_strided(query.data(),keys.data(),values.data(),actual.data(),scratch.data(),std::numeric_limits<std::size_t>::max(),dim,stride));
        }
        // Online tiled causal attention against the independent per-query reference,
        // including KV/query tile boundaries, nonzero prefix and extreme scores.
        for(std::size_t n:{std::size_t(1),std::size_t(3),std::size_t(4),std::size_t(5),std::size_t(31),std::size_t(32),std::size_t(33),std::size_t(67)})
          for(std::size_t prefix:{std::size_t(0),std::size_t(3),std::size_t(31),std::size_t(40)})
          for(std::size_t dim:{std::size_t(2),std::size_t(7),std::size_t(15),std::size_t(16),std::size_t(17),std::size_t(48),std::size_t(65),std::size_t(128)}) {
            const auto qs=dim+3,ks=dim+5,len=prefix+n; std::vector<float> query(n*qs),key(len*ks),val(len*ks),got(n*qs,-999),ref(dim);
            std::vector<double> scratch(4*(dim+2)+32),reference_scratch(len+dim);
            for(std::size_t t=0;t<n;++t)for(std::size_t d=0;d<dim;++d) query[t*qs+d]=float(int((t*13+d*7)%37)-18)*((prefix==40)?20.f:0.1f);
            for(std::size_t t=0;t<len;++t)for(std::size_t d=0;d<dim;++d){key[t*ks+d]=float(int((t*17+d*11)%41)-20)*((prefix==40)?20.f:0.05f);val[t*ks+d]=float(int((t*19+d*13)%43)-21)/19;}
            check(attention_tiled_causal(query.data(),key.data(),val.data(),got.data(),scratch.data(),n,prefix,dim,qs,ks));
            for(std::size_t t=0;t<n;++t){
                check(attention_strided(query.data()+t*qs,key.data(),val.data(),ref.data(),reference_scratch.data(),prefix+t+1,dim,ks));
                for(std::size_t d=0;d<dim;++d)check(near(got[t*qs+d],ref[d],2e-6f));
                for(std::size_t d=dim;d<qs;++d)check(got[t*qs+d]==-999);
            }
            got[0]=42;check(!attention_tiled_causal(query.data(),key.data(),val.data(),got.data(),scratch.data(),n,prefix,dim,dim-1,ks)&&got[0]==42);
            check(!attention_tiled_causal(query.data(),key.data(),val.data(),got.data(),scratch.data(),n,std::numeric_limits<std::size_t>::max(),dim,qs,ks));
        }
        // Independent FP64 full-softmax oracle, including uneven partitions,
        // long histories, extreme scores, strided GQA and failure atomicity.
        for(std::size_t threads:{1u,2u,4u}){ThreadPool pool(threads);
          for(std::size_t len:{1u,2u,3u,31u,65u,513u})for(std::size_t dim:{3u,16u,33u}){
            const auto stride=dim+7;std::vector<float> query(dim),keys(len*stride),vals(len*stride),got(dim,-33);
            for(std::size_t j=0;j<dim;++j)query[j]=float(int((j*13)%19)-9)*7;
            for(std::size_t t=0;t<len;++t)for(std::size_t j=0;j<dim;++j){keys[t*stride+j]=float(int((t*7+j*11)%23)-11)*4;vals[t*stride+j]=float(int((t*13+j*5)%29)-14)/7;}
            std::vector<double> logits(len);double maximum=-std::numeric_limits<double>::infinity();
            for(std::size_t t=0;t<len;++t){double dot=0;for(std::size_t j=0;j<dim;++j)dot+=double(query[j])*keys[t*stride+j];logits[t]=dot/std::sqrt(double(dim));maximum=std::max(maximum,logits[t]);}
            double denominator=0;for(auto& x:logits){x=std::exp(x-maximum);denominator+=x;}
            check(attention_split_history(query.data(),keys.data(),vals.data(),got.data(),len,dim,stride,pool));
            for(std::size_t j=0;j<dim;++j){double expected=0;for(std::size_t t=0;t<len;++t)expected+=logits[t]*vals[t*stride+j];check(std::abs(got[j]-expected/denominator)<2e-6);}
            got[0]=42;check(!attention_split_history(query.data(),keys.data(),vals.data(),got.data(),len,dim,dim-1,pool)&&got[0]==42);
            keys[0]=std::numeric_limits<float>::quiet_NaN();check(!attention_split_history(query.data(),keys.data(),vals.data(),got.data(),len,dim,stride,pool)&&got[0]==42);
          }}
        check(!attention(q,kv.keys(),kv.values(),out,0,2));
        check(kv.rewind(1) && !kv.rewind(2) && kv.append(k2,b) && kv.append(k1,a) && !kv.append(k1,a));
        kv.reset(); check(kv.size()==0 && kv.append(k2,b) && kv.keys()[1]==1);
        check(attention(q,kv.keys(),kv.values(),out,1,2) && near(out[0],6));
        // Growth across 8/16 boundaries, aliases into prior storage, reset and rewind.
        { KVCache grow(2,17);for(int i=0;i<8;++i)check(grow.append(k1,a));
          check(grow.append(grow.keys(),grow.values()) && grow.keys()[16]==1 && grow.values()[16]==2);
          for(int i=9;i<17;++i)check(grow.append(k2,b));check(!grow.append(k1,a));
          for(int i=0;i<8;++i)check(grow.keys()[2*i]==1 && grow.values()[2*i]==2);
          check(grow.rewind(2) && grow.append(k1,a));grow.reset();check(grow.append(k2,b) && grow.keys()[1]==1); }
        bool threw=false; try { KVCache invalid(0,3); } catch (const std::invalid_argument&) { threw=true; } check(threw);
        std::cout << "CPU transformer ops tests passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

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
        // TurboQ4 (planar-inspired 4-bit) KV cache semantics.
        {
            // Default stays exact FP32.
            KVCache fp(4,8);
            check(fp.precision()==KVPrecision::FP32);
            const float kk[]={1,2,3,4}, vv[]={5,6,7,8};
            check(fp.append(kk,vv));
            check(fp.storage_bytes()==1u*4u*4u*2u);
            check(fp.keys()[2]==3 && fp.values()[3]==8);
            // TurboQ4: packed state is much smaller, view materialized via dequantize.
            KVCache tq(4,8,KVPrecision::TurboQ4);
            check(tq.precision()==KVPrecision::TurboQ4);
            check(tq.head_dim()==4 && tq.kv_heads()==1);
            check(tq.storage_bytes()==0u);
            check(tq.append(kk,vv));
            // packed bytes: length * kv_heads * (4 norm + (head_dim+1)/2 pack) * 2 (k+v)
            check(tq.storage_bytes()==1u*1u*(4u+2u)*2u);
            check(tq.keys()==nullptr && tq.values()==nullptr);  // FP32 views not retained
            std::vector<float> tk, tv;
            check(tq.dequantize_full(tk, tv));
            check(tk.size()==4 && tv.size()==4);
            check(tk[0]!=3 && tv[3]!=4);  // not bit-identical (approximation)
            double n_exact=std::sqrt(1*1+2*2+3*3+4*4);
            double n_view=std::sqrt(tk[0]*tk[0]+tk[1]*tk[1]+tk[2]*tk[2]+tk[3]*tk[3]);
            check(std::abs(n_view-n_exact)<0.5);  // norm nearly preserved
            check(tq.rewind(1) && tq.size()==1 && !tq.rewind(2));
            tq.reset(); check(tq.size()==0 && tq.storage_bytes()==0u);
            check(tq.append(vv,kk) && tq.append(vv,kk));
            check(tq.rewind(1) && tq.size()==1);
            tq.reset();
            check(tq.append(kk,vv) && tq.append(vv,kk));
            std::vector<float> k2, v2;
            check(tq.dequantize_full(k2, v2) && k2.size()==8);
            double dot=0; for(std::size_t i=0;i<8;++i) dot += double(k2[i])*k2[i];
            check(dot>0);
            // Determinism: two identical caches keep identical packed state.
            { KVCache a(4,8,KVPrecision::TurboQ4), b(4,8,KVPrecision::TurboQ4);
              check(a.append(kk,vv) && b.append(kk,vv) && a.append(vv,kk) && b.append(vv,kk));
              check(a.storage_bytes()==b.storage_bytes());
              std::vector<float> ka, va, kb, vb;
              check(a.dequantize_full(ka, va) && b.dequantize_full(kb, vb));
              for(std::size_t i=0;i<4;++i) check(ka[i]==kb[i] && va[i]==vb[i]);
              // Reset then re-append: re-derives identical packed state.
              a.reset();b.reset();
              check(a.append(kk,vv) && b.append(kk,vv));
              check(a.dequantize_full(ka, va) && b.dequantize_full(kb, vb));
              for(std::size_t i=0;i<4;++i) check(ka[i]==kb[i] && va[i]==vb[i]);
              check(a.storage_bytes()==b.storage_bytes()); }
            // set_precision requires an empty cache and cannot run on committed KV.
            { KVCache c(4,8);
              c.set_precision(KVPrecision::TurboQ4);
              check(c.precision()==KVPrecision::TurboQ4);
              bool threw2=false; try { c.append(kk,vv); c.set_precision(KVPrecision::FP32);} catch (const std::logic_error&) { threw2=true; }
              check(threw2);
              c.reset(); c.set_precision(KVPrecision::FP32);
              check(c.precision()==KVPrecision::FP32 && c.size()==0 && c.storage_bytes()==0u); }
            // FP32 cache unaffected by storage-bytes semantics and stays exact.
            { KVCache c(4,8);
              check(c.append(kk,vv));
              check(c.storage_bytes()==4u*2u*4u);
              check(c.keys()[3]==4 && c.values()[0]==5); }
        }
        // Rewind trims the packed state in TurboQ4 mode.
        { KVCache tq2(8,8,KVPrecision::TurboQ4);
          std::vector<float> kb(8), vb(8);
          for(std::size_t t=0;t<8;++t)
          for(std::size_t i=0;i<8;++i){ float v=float(int((t*13+i*7)%23)-11)/9; kb[i]=v; vb[i]=v+1; }
            check(tq2.append(kb.data(),vb.data()));
            // Width 8, head_dim 8 → 1 kv head, pack_head 4; view trimmed after rewind.
            check(tq2.rewind(1) && tq2.size()==1);
            std::vector<float> tk, tv;
            check(tq2.dequantize_full(tk, tv) && tk.size()==8 && tv.size()==8);
            check(tq2.storage_bytes()==1u*(4u+4u)*2u); }
        // Per-kv-head slice: width 8, head_dim 2 → 4 kv heads, one pack byte each.
        { KVCache tq3(8,8,KVPrecision::TurboQ4,2);
          check(tq3.kv_heads()==4 && tq3.head_dim()==2);
          check(tq3.storage_bytes()==0u);
          const float k0[]={1,2,3,4,5,6,7,8}, v0[]={0.5f,-0.5f,1.5f,-1.5f,2.5f,-2.5f,3.5f,-3.5f};
          check(tq3.append(k0,v0));
          // storage: 1 position * 4 heads * (4 norm + 1 pack) * 2 = 40 bytes
          check(tq3.storage_bytes()==1u*4u*(4u+1u)*2u);
          std::vector<float> tmp(2);
          for(std::size_t h=0;h<4;++h) {
              check(tq3.dequantize_head_range(h, 0, 1, tmp.data()));
              const double n_exact=std::sqrt(k0[h*2]*k0[h*2]+k0[h*2+1]*k0[h*2+1]);
              const double n_view=std::sqrt(tmp[0]*tmp[0]+tmp[1]*tmp[1]);
              check(std::abs(n_view-n_exact)<0.5);  // slice norm nearly preserved
              check(tq3.dequantize_value_head_range(h, 0, 1, tmp.data()));
              const double v_exact=std::sqrt(v0[h*2]*v0[h*2]+v0[h*2+1]*v0[h*2+1]);
              const double v_view=std::sqrt(tmp[0]*tmp[0]+tmp[1]*tmp[1]);
              check(std::abs(v_view-v_exact)<0.5);
          }
          // Bounds: dequantize out-of-range or overflowing ranges fails.
          check(!tq3.dequantize_head_range(4, 0, 1, tmp.data()));
          check(!tq3.dequantize_head_range(1, 0, 2, tmp.data()));
          check(!tq3.dequantize_head_range(1, 1, 1, tmp.data())); }
        // Packed attention kernels match the FP32 kernels (approximation).
        { std::vector<float> q(4), kn(4), vc(4);
          for(std::size_t i=0;i<4;++i){ q[i]=1.0f+float(i)*0.5f; kn[i]=0.5f*float(i+2); vc[i]=0.25f*float(5-i); }
          KVCache fp2(4,4,KVPrecision::FP32);
          KVCache tq4(4,4,KVPrecision::TurboQ4);
          check(fp2.append(kn.data(), vc.data()));
          check(tq4.append(kn.data(), vc.data()));
          for (std::size_t j = 0; j < 2; ++j) {
              for (std::size_t i = 0; i < 4; ++i) { kn[i] = 0.3f + float(j * 4 + i); vc[i] = 0.6f - 0.1f * float(i); }
              check(fp2.append(kn.data(), vc.data()));
              check(tq4.append(kn.data(), vc.data()));
          }
          const std::size_t n_pos = fp2.size();
          std::vector<float> scratch_k(128 * 4), scratch_v(128 * 4);
          std::vector<float> out_fp(4), out_tq(4);
          std::vector<double> s_fp(n_pos + 4), s_tq(n_pos + 4);
          check(attention_strided(q.data(), fp2.keys(), fp2.values(), out_fp.data(), s_fp.data(), n_pos, 4, 4));
          check(attention_strided_packed(q.data(), tq4, 0, out_tq.data(), s_tq.data(), n_pos, 128, scratch_k.data(), scratch_v.data()));
          for (std::size_t i = 0; i < 4; ++i)
              check(std::abs(out_tq[i] - out_fp[i]) < 0.1);  // approximation, not parity
          // Sinks + window variant.
          const std::size_t total = fp2.size();
          std::vector<float> ws_k((1 + 3) * 4), ws_v((1 + 3) * 4);
          check(attention_windowed(q.data(), fp2.keys(), fp2.values(), out_fp.data(), s_fp.data(), total, 1, 3, 4, 4, false, 0.0));
          check(attention_windowed_packed(q.data(), tq4, 0, out_tq.data(), s_tq.data(), total, 1, 3, ws_k.data(), ws_v.data(), false, 0.0));
          for (std::size_t i = 0; i < 4; ++i)
              check(std::abs(out_tq[i] - out_fp[i]) < 0.1);
          // Bounds: packed kernels reject invalid head / empty length.
          check(!attention_strided_packed(q.data(), tq4, 4, out_tq.data(), s_tq.data(), total, 128, scratch_k.data(), scratch_v.data()));
          check(!attention_strided_packed(nullptr, tq4, 0, out_tq.data(), s_tq.data(), total, 128, scratch_k.data(), scratch_v.data()));
          check(!attention_strided_packed(q.data(), tq4, 0, out_tq.data(), s_tq.data(), 0, 128, scratch_k.data(), scratch_v.data())); }
        std::cout << "CPU transformer ops tests passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

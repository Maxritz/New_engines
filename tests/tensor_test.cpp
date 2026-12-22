#include <algorithm>
#include "engine/tensor.h"
#include "engine/quant.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <thread>
#include <stdexcept>
#include <vector>

using Bytes=std::vector<std::uint8_t>;
static void put(Bytes& b,std::uint64_t v,unsigned n) { for(unsigned i=0;i<n;++i) b.push_back(std::uint8_t(v>>(8*i))); }
static void str(Bytes& b,const char* s) { std::string text(s); put(b,text.size(),8); b.insert(b.end(),text.begin(),text.end()); }
static void check(bool b) { if (!b) throw std::runtime_error("tensor test failed"); }
static engine::gguf::TensorData make(std::uint32_t type,std::uint64_t cols,std::uint64_t rows,Bytes bytes) {
    engine::gguf::Tensor t{}; t.name="weights"; t.type=type; t.dimensions={cols,rows}; t.byte_size=bytes.size();
    return {t,std::move(bytes)};
}
int main() {
    const char* path="tensor_test_fixture.tmp";
    try {
        // Exercise a GGUF file through inspect -> bounded read -> quantized matvec.
        Bytes file={'G','G','U','F'}; put(file,3,4); put(file,1,8); put(file,0,8);
        str(file,"weight"); put(file,2,4); put(file,32,8); put(file,2,8); put(file,8,4); put(file,0,8);
        while(file.size()%32) file.push_back(0);
        for(int r=0;r<2;++r) { file.push_back(0); file.push_back(0x38); for(int i=0;i<32;++i) file.push_back(std::uint8_t(i-16+r)); }
        {std::ofstream f(path,std::ios::binary); f.write(reinterpret_cast<const char*>(file.data()),file.size()); check(bool(f));}
        engine::cpu::Matrix m(engine::gguf::read_tensor(path,"weight",68));
        check(m.rows()==2 && m.cols()==32);
        float x[32],row[32],y[2]; for(int i=0;i<32;++i) x[i]=float(i%5-2);
        m.multiply(x,y);
        for(int r=0;r<2;++r) { m.row(r,row); double expected=0; for(int i=0;i<32;++i) { check(row[i]==.5f*(i-16+r)); expected+=row[i]*x[i]; } check(std::abs(y[r]-expected)<1e-5); }
        float partial[1]={};m.multiply_rows(x,partial,1,1);check(std::abs(partial[0]-y[1])<1e-6f);
        bool range_bad=false;try {m.multiply_rows(x,partial,2,1);}catch(const std::out_of_range&){range_bad=true;}check(range_bad);
        bool slice_bad=false;try{m.multiply_batch_rows(x,partial,1,2,1);}catch(const std::out_of_range&){slice_bad=true;}check(slice_bad);
        bool conversion_bad=false;try{m.multiply_batch(x,y,1,static_cast<engine::cpu::BatchConversion>(42));}catch(const std::invalid_argument&){conversion_bad=true;}check(conversion_bad);
        slice_bad=false;try{m.multiply_batch_rows(x,partial,1,0,0);}catch(const std::out_of_range&){slice_bad=true;}check(slice_bad);
        { // Four-row batched projection into disjoint strided slices.
            constexpr std::size_t n=4,stride=5;float inputs[n*32],ref[n*2],out[n*stride];
            for(std::size_t i=0;i<n*32;++i)inputs[i]=float(int(i%17)-8)/7;
            m.multiply_batch(inputs,ref,n);std::fill(std::begin(out),std::end(out),-987.f);
            const bool supported=m.multiply_batch4_q8_rows_strided(inputs,out+1,1,1,stride);
            if(supported)for(std::size_t t=0;t<n;++t){check(std::abs(out[t*stride+1]-ref[t*2+1])<1e-5f);for(std::size_t j=0;j<stride;++j)if(j!=1)check(out[t*stride+j]==-987.f);}
            else for(float value:out)check(value==-987.f);
            bool invalid=false;try{m.multiply_batch4_q8_rows_strided(inputs,out,2,1,stride);}catch(const std::out_of_range&){invalid=true;}check(invalid);
            invalid=false;try{m.multiply_batch4_q8_rows_strided(inputs,out,0,2,1);}catch(const std::out_of_range&){invalid=true;}check(invalid);
        }
        bool bad=false; try { m.row(2,row); } catch(const std::out_of_range&) { bad=true; } check(bad);
        // F32 batch vs independent double reference across row/column/token tails.
        { std::mt19937 gen(701);
          for(std::size_t nr:{1u,3u,8u,17u})for(std::size_t nc:{1u,7u,8u,9u,31u,32u,33u,97u,288u})for(std::size_t nt:{1u,2u,3u,4u,5u,7u,8u,9u,17u}){
            Bytes bytes;std::vector<float>w(nr*nc),x(nt*nc),out(nt*nr);
            for(auto& v:w){v=float(int(gen()%2001)-1000)/173.f;std::uint32_t bits;std::memcpy(&bits,&v,4);put(bytes,bits,4);}
            for(auto&v:x)v=float(int(gen()%2001)-1000)/197.f;
            engine::cpu::Matrix a(make(0,nc,nr,std::move(bytes)));a.multiply_batch(x.data(),out.data(),nt);
            for(std::size_t first=0;first<nr;++first){const auto count=nr-first;std::vector<float> slice(nt*count);a.multiply_batch_rows(x.data(),slice.data(),nt,first,count);for(std::size_t t=0;t<nt;++t)for(std::size_t r=0;r<count;++r)check(std::abs(slice[t*count+r]-out[t*nr+first+r])<0.002f);}
            for(std::size_t t=0;t<nt;++t)for(std::size_t r=0;r<nr;++r){double want=0;for(std::size_t c=0;c<nc;++c)want+=double(w[r*nc+c])*x[t*nc+c];check(std::isfinite(out[t*nr+r]) && std::abs(out[t*nr+r]-want)<0.002+0.00002*std::abs(want));}
          }
        }
        // Automatic F16C dispatch must match the software-scale FP32 kernels,
        // including half zero/subnormal/normal scales and nonzero row slices.
        {std::mt19937 gen(837);const std::uint16_t halves[]={0x0000,0x8000,0x0001,0x03ff,0x0400,0x3800,0xbc00};
         for(std::uint32_t type:{6u,7u,12u,20u}){
          const std::size_t rows=9,block=type==12?256:32,cols=block*3,bytes=type==12?144:type==6?22:type==7?24:18;
          Bytes raw(rows*3*bytes);for(auto& v:raw)v=std::uint8_t(gen());
          for(std::size_t b=0;b<rows*3;++b){auto* p=raw.data()+b*bytes;auto h=halves[b%7];p[0]=h&255;p[1]=h>>8;if(type==7||type==12){h=halves[(b+3)%7];p[2]=h&255;p[3]=h>>8;}}
          engine::cpu::Matrix m(make(type,cols,rows,raw));std::vector<float>x(8*cols),got(8*rows),ref(8*rows);for(auto&v:x)v=float(int(gen()%201)-100)/37.f;
          m.multiply_batch(x.data(),got.data(),8);
          auto fn=type==6?engine::cpu::gemm8_q5_0:type==7?engine::cpu::gemm8_q5_1:type==12?engine::cpu::gemm8_q4_k:engine::cpu::gemm8_iq4_nl;
          check(fn(raw.data(),x.data(),ref.data(),rows,cols));for(std::size_t j=0;j<got.size();++j)check(got[j]==ref[j]);
          m.multiply_rows(x.data(),got.data(),2,5);auto gemv=type==6?engine::cpu::gemv_q5_0:type==7?engine::cpu::gemv_q5_1:type==12?engine::cpu::gemv_q4_k:engine::cpu::gemv_iq4_nl;check(gemv(raw.data()+2*3*bytes,x.data(),ref.data(),5,cols));for(int j=0;j<5;++j)check(got[j]==ref[j]);
         }
        }
        // Q8_0/Q6_K batch paths including token/row tails, against independent
        // double accumulation over separately decoded weights.
        { std::mt19937 gen(501);for(int type:{8,14})for(std::size_t nr:{1u,3u,9u})for(int nt:{1,3,4,5,8,9}){
            const std::size_t nc=type==8?96:512, block=type==8?32:256,bs=type==8?34:210;Bytes bytes(nr*(nc/block)*bs);
            for(std::size_t b=0;b<nr*(nc/block);++b){auto* p=bytes.data()+b*bs;for(std::size_t j=0;j<bs;++j)p[j]=std::uint8_t(gen());if(type==8){p[0]=0;p[1]=0x38;}else{p[208]=0;p[209]=0x38;}}
            engine::cpu::Matrix a(make(type,nc,nr,std::move(bytes)));std::vector<float>x(nt*nc),out(nt*nr),w(nc);for(auto&v:x)v=float(int(gen()%2001)-1000)/800.f;a.multiply_batch(x.data(),out.data(),nt);
            for(std::size_t first=0;first<nr;++first){auto count=nr-first;std::vector<float> slice(nt*count);a.multiply_batch_rows(x.data(),slice.data(),nt,first,count);for(int t=0;t<nt;++t)for(std::size_t r=0;r<count;++r)check(std::abs(slice[t*count+r]-out[t*nr+first+r])<0.02f);}
            for(std::size_t r=0;r<nr;++r){a.row(r,w.data());for(int t=0;t<nt;++t){double want=0;for(std::size_t j=0;j<nc;++j)want+=double(w[j])*x[t*nc+j];check(std::isfinite(out[t*nr+r]) && std::abs(out[t*nr+r]-want)<0.05+0.00004*std::abs(want));}}
        }}
        // Q6_K four-token strided row partitions, including tails and padding.
        {std::mt19937 gen(788);constexpr std::size_t cols=512,nt=4;
         for(std::size_t rows:{1u,3u,7u,9u,17u}){
            Bytes raw(rows*(cols/256)*210);for(std::size_t b=0;b<rows*(cols/256);++b){auto* p=raw.data()+b*210;for(int j=0;j<210;++j)p[j]=std::uint8_t(gen());p[208]=0;p[209]=0x38;}
            engine::cpu::Matrix a(make(14,cols,rows,std::move(raw)));std::vector<float>x(nt*cols),ref(nt*rows);for(auto& v:x)v=float(int(gen()%201)-100)/31.f;a.multiply_batch(x.data(),ref.data(),nt);
            const auto stride=rows+3;for(std::size_t first=0;first<rows;++first)for(std::size_t count=1;count<=rows-first;++count){
                std::vector<float> out(nt*stride,-999.f);const bool supported=a.multiply_batch4_q6_rows_strided(x.data(),out.data()+1,first,count,stride);
                for(std::size_t t=0;t<nt;++t)for(std::size_t j=0;j<stride;++j){const float value=out[t*stride+j];if(supported && j>=1 && j<1+count)check(value==ref[t*rows+first+j-1]);else check(value==-999.f);}
            }
         }
        }
        // Q8 four-token strided row partitions: odd tails, nonzero starts,
        // untouched padding and signed values/scales. Scalar build returns false.
        {std::mt19937 gen(787);constexpr std::size_t cols=96,nt=4;
         for(std::size_t rows:{1u,2u,3u,7u,8u,9u,17u}){
            Bytes raw(rows*(cols/32)*34);for(std::size_t b=0;b<rows*(cols/32);++b){auto* p=raw.data()+b*34;p[0]=std::uint8_t(gen());p[1]=std::uint8_t((gen()%12+8)<<2 | ((b%2)?128:0));for(int i=0;i<32;++i)p[2+i]=std::uint8_t(gen());}
            engine::cpu::Matrix a(make(8,cols,rows,std::move(raw)));std::vector<float>x(nt*cols),ref(nt*rows);for(auto& v:x)v=float(int(gen()%201)-100)/31.f;a.multiply_batch(x.data(),ref.data(),nt);
            const auto stride=rows+3;for(std::size_t first=0;first<rows;++first)for(std::size_t count=1;count<=rows-first;++count){
                std::vector<float> out(nt*stride,-999.f);const bool supported=a.multiply_batch4_q8_rows_strided(x.data(),out.data()+1,first,count,stride);
                for(std::size_t t=0;t<nt;++t)for(std::size_t j=0;j<stride;++j){const float value=out[t*stride+j];if(supported && j>=1 && j<1+count){const auto want=ref[t*rows+first+j-1];check(std::isfinite(value) && std::abs(value-want)<0.003f+0.0001f*std::abs(want));}else check(value==-999.f);}
            }
         }
        }
        // Packed Q8_0 head: arbitrary row slices, padded tails and negative weights/scales.
        std::mt19937 rng(7);
        for(std::size_t nr:{std::size_t(1),std::size_t(7),std::size_t(8),std::size_t(9),std::size_t(17)}) {
            constexpr std::size_t nc=96,blocks=3;Bytes data(nr*blocks*34);std::vector<float> inp(nc),baseline(nr),got(nr);
            for(auto& v:inp)v=float(int(rng()%201)-100)/37.f;
            for(std::size_t b=0;b<nr*blocks;++b){auto* p=data.data()+b*34;p[0]=std::uint8_t(rng());p[1]=std::uint8_t(0x30|(rng()%12)|((b%2)?0x80:0));for(int k=0;k<32;++k)p[2+k]=std::uint8_t(rng());}
            engine::cpu::Matrix head(make(8,nc,nr,data));head.multiply(inp.data(),baseline.data());
            for(int nt:{1,2,3,4,7,8,9}) {
                std::vector<float> activ(nc*nt),ref(nr*nt),val(nr*nt);
                for(auto& v:activ)v=float(int(rng()%2001)-1000)/71.f;
                activ[0]=-127.f;auto q=engine::cpu::pack_ggml_q8_activations(activ.data(),nt,nc,false);
                head.multiply_q8(q.data(),ref.data(),nt);
                if(head.prepare_q8_integer_rows8()){
                    check(head.q8_integer_rows8_bytes()==((nr+7)/8)*blocks*272);
                    for(std::size_t first=0;first<nr;++first)for(std::size_t n=0;n<=nr-first;++n){
                        head.multiply_q8_rows(q.data(),val.data(),nt,first,n);
                        for(int t=0;t<nt;++t)for(std::size_t j=0;j<n;++j){float a=ref[t*nr+first+j],b=val[t*n+j];check(std::abs(a-b)<0.003f+std::abs(a)*0.0001f);}
                    }
                    head.clear_q8_integer_rows8();check(head.q8_integer_rows8_bytes()==0);
                }
            }
            if(head.prepare_q8_fp32_rows8()) {
                check(head.q8_fp32_rows8_bytes()==((nr+7)/8)*blocks*272);head.multiply(inp.data(),got.data());
                for(std::size_t r=0;r<nr;++r)check(std::abs(baseline[r]-got[r])<0.002f+std::abs(baseline[r])*0.0001f);
                for(std::size_t first=0;first<nr;++first)for(std::size_t n=0;n<=nr-first;++n){head.multiply_rows(inp.data(),got.data(),first,n);for(std::size_t j=0;j<n;++j)check(std::abs(baseline[first+j]-got[j])<0.002f+std::abs(baseline[first+j])*0.0001f);}
                {constexpr int nt=4;const auto stride=nr+2;std::vector<float> activ(nt*nc),base(nt*nr),val(nt*stride);for(auto& v:activ)v=float(int(rng()%2001)-1000)/71.f;
                 head.multiply_batch(activ.data(),base.data(),nt);
                 for(std::size_t first=0;first<nr;++first)for(std::size_t count=1;count<=nr-first;++count){std::fill(val.begin(),val.end(),-999.f);
                    const bool supported=head.multiply_batch4_q8_packed_rows_strided(activ.data(),val.data()+1,first,count,stride);
                    for(int t=0;t<nt;++t)for(std::size_t j=0;j<stride;++j){if(supported && j>=1 && j<1+count){const auto want=base[t*nr+first+j-1];check(std::isfinite(val[t*stride+j]) && std::abs(val[t*stride+j]-want)<0.003f+0.0001f*std::abs(want));}else check(val[t*stride+j]==-999.f);}
                 }
                 for(std::size_t first=0;first<nr;++first)for(std::size_t count=0;count<=nr-first;++count){
                    std::vector<std::vector<float>> scattered(nt,std::vector<float>(count+2,-999.f));
                    float* ptr[nt];for(int t=0;t<nt;++t)ptr[t]=scattered[t].data()+1;
                    const bool supported=head.multiply_batch4_q8_packed_rows_scattered(activ.data(),ptr,first,count);
                    for(int t=0;t<nt;++t){check(scattered[t].front()==-999.f && scattered[t].back()==-999.f);
                        for(std::size_t j=0;j<count;++j){const auto want=base[t*nr+first+j];
                            if(supported)check(std::isfinite(ptr[t][j]) && std::abs(ptr[t][j]-want)<0.003f+0.0001f*std::abs(want));
                            else check(ptr[t][j]==-999.f);}}
                 }}
                std::vector<float> single_chain(nr);head.multiply(inp.data(),single_chain.data());
                head.set_q8_rows8_four(true);
                for(std::size_t first=0;first<nr;++first)for(std::size_t n=0;n<=nr-first;++n){
                    head.multiply_rows(inp.data(),got.data(),first,n);
                    for(std::size_t j=0;j<n;++j)check(std::abs(single_chain[first+j]-got[j])<0.002f+std::abs(single_chain[first+j])*0.0001f);
                }
                head.set_q8_rows8_four(false);
                head.clear_q8_fp32_rows8();check(head.q8_fp32_rows8_bytes()==0);head.multiply(inp.data(),got.data());
                for(std::size_t r=0;r<nr;++r)check(got[r]==baseline[r]);
            }
        }
        // Expanded IQ4 row-interleaving, mixed token and row tails.
        for(std::size_t nr:{std::size_t(1),std::size_t(7),std::size_t(8),std::size_t(9),std::size_t(17)}) {
            constexpr std::size_t nc=96,blocks=3;Bytes data(nr*blocks*18);
            for(std::size_t b=0;b<nr*blocks;++b){auto* p=data.data()+b*18;p[0]=std::uint8_t(rng());p[1]=std::uint8_t(0x30|(rng()%12)|((b%2)?0x80:0));for(int k=0;k<16;++k)p[2+k]=std::uint8_t(rng());}
            engine::cpu::Matrix matrix(make(20,nc,nr,data));
            for(int nt:{1,2,3,4,7,8,9}){std::vector<float>x(nc*nt),ref(nr*nt),val(nr*nt);for(auto&v:x)v=float(int(rng()%2001)-1000)/71.f;
                auto q=engine::cpu::pack_ggml_q8_activations(x.data(),nt,nc,false);matrix.multiply_q8(q.data(),ref.data(),nt);
                if(matrix.prepare_q8_integer_rows8()){
                    check(matrix.q8_integer_rows8_bytes()==((nr+7)/8)*blocks*272);
                    for(std::size_t first=0;first<nr;++first)for(std::size_t n=0;n<=nr-first;++n){matrix.multiply_q8_rows(q.data(),val.data(),nt,first,n);
                        for(int t=0;t<nt;++t)for(std::size_t j=0;j<n;++j){float a=ref[t*nr+first+j],b=val[t*n+j];check(a==b);}}
                    matrix.clear_q8_integer_rows8();
                }
            }
        }
        // Q5_0 high-bit expansion, arbitrary row/token tails, exact reduction.
        for(std::size_t nr:{std::size_t(1),std::size_t(7),std::size_t(8),std::size_t(9),std::size_t(17)}) {
            constexpr std::size_t nc=96,blocks=3;Bytes data(nr*blocks*22);
            for(std::size_t b=0;b<nr*blocks;++b){auto* p=data.data()+b*22;p[0]=std::uint8_t(rng());p[1]=std::uint8_t(0x30|(rng()%12)|((b%2)?0x80:0));for(int k=0;k<20;++k)p[2+k]=std::uint8_t(rng());}
            engine::cpu::Matrix matrix(make(6,nc,nr,data));
            for(int nt:{1,2,3,4,7,8,9}){std::vector<float>x(nc*nt),ref(nr*nt),val(nr*nt);for(auto&v:x)v=float(int(rng()%2001)-1000)/71.f;
                auto q=engine::cpu::pack_ggml_q8_activations(x.data(),nt,nc,false);matrix.multiply_q8(q.data(),ref.data(),nt);
                if(matrix.prepare_q8_integer_rows8()){
                    check(matrix.q8_integer_rows8_bytes()==((nr+7)/8)*blocks*272);
                    for(std::size_t first=0;first<nr;++first)for(std::size_t n=0;n<=nr-first;++n){matrix.multiply_q8_rows(q.data(),val.data(),nt,first,n);
                        for(int t=0;t<nt;++t)for(std::size_t j=0;j<n;++j)check(ref[t*nr+first+j]==val[t*n+j]);}
                    matrix.clear_q8_integer_rows8();
                }
            }
        }
        // Signed-dot saturation edge: -128 weights and -127/+127 activations.
        {
            Bytes data(9*34);for(int r=0;r<9;++r){data[r*34]=0;data[r*34+1]=0x3c;for(int k=0;k<32;++k)data[r*34+2+k]=0x80;}
            engine::cpu::Matrix head(make(8,32,9,data));engine::cpu::Q8ActivationBlock q{};q.scale=1;for(int j=0;j<32;++j)q.values[j]=std::int8_t(j%2?-127:127);q.sum=0;q.affine_sum=0;
            float expected[9],actual[9];head.multiply_q8(&q,expected,1);
            if(head.prepare_q8_integer_rows8()){head.multiply_q8(&q,actual,1);for(int i=0;i<9;++i)check(expected[i]==actual[i] && actual[i]==0);
                for(int j=0;j<32;++j)q.values[j]=-127;q.sum=-4064;q.affine_sum=-4064;
                head.multiply_q8(&q,actual,1);for(float v:actual)check(v==float(128*127*32));}
        }
        // F16 and F32 matrix handling uses explicit little-endian conversion.
        engine::cpu::Matrix f16(make(1,2,1,Bytes{0,0x3c,0,0xc0}));
        float vx[]={3,4}, vy[2]; f16.multiply(vx,vy); check(vy[0]==-5); f16.row(0,vy); check(vy[0]==1 && vy[1]==-2);
        engine::cpu::Matrix f32(make(0,2,1,Bytes{0,0,0x80,0x3f,0,0,0,0xc0}));
        f32.multiply(vx,vy); check(vy[0]==-5);
        Bytes q4(18,0x97); q4[0]=0; q4[1]=0x3c; engine::cpu::Matrix four(make(2,32,1,q4));
        four.row(0,row); for(int i=0;i<16;++i) check(row[i]==-1 && row[i+16]==1);
        Bytes q3(110,0); q3[108]=0; q3[109]=0x3c;
        engine::cpu::Matrix three(make(11,256,1,q3));
        std::vector<float> q3row(256), q3x(256,1); three.row(0,q3row.data()); three.multiply(q3x.data(),vy);
        double sum=0; for(float v:q3row) sum+=v; check(vy[0]==sum);
        for (int type=12;type<=14;++type) {
            const int bytes=type==12?144:type==13?176:type==23?136:210;
            Bytes packed(bytes*2,0);
            for (int b=0;b<2;++b) {
                auto* p=packed.data()+b*bytes;
                if (type==14) {
                    p[209]=0x3c; for(int i=0;i<16;++i) p[192+i]=1;
                } else {
                    p[1]=0x3c;
                    for(int i=0;i<4;++i) { p[4+i]=1; p[12+i]=1; }
                    if(type==13) for(int i=0;i<32;++i) p[16+i]=0xaa;
                    for(int i=0;i<128;++i) p[(type==13?48:16)+i]=0x21;
                }
            }
            engine::cpu::Matrix matrix(make(type,512,1,packed));
            std::vector<float> decoded(512), xx(512,1); matrix.row(0,decoded.data()); matrix.multiply(xx.data(),vy);
            double expected=0;
            for(int i=0;i<512;++i) {
                float want=type==14?-32.f:(i/32)%2 ? (type==13?18.f:2.f) : 1.f;
                check(decoded[i]==want); expected+=want;
            }
            check(vy[0]==expected);
        }
        { // Shared layout: equal content, different content, lifecycle and concurrent preparation.
            Bytes raw(9*34,0);for(std::size_t r=0;r<9;++r){raw[r*34+1]=0x3c;for(int k=0;k<32;++k)raw[r*34+2+k]=std::uint8_t(r+k);}
            auto changed=raw;changed[2]^=7;
            engine::cpu::Matrix a(make(8,32,9,raw)),b(make(8,32,9,raw)),c(make(8,32,9,changed));
            float xx[32],aa[9],bb[9],cc[9],ccref[9];for(float& v:xx)v=1.f;
            c.multiply(xx,ccref);
            bool ok1=false,ok2=false;std::thread t1([&]{ok1=a.prepare_q8_fp32_rows8();}),t2([&]{ok2=b.prepare_q8_fp32_rows8();});t1.join();t2.join();check(ok1==ok2);
            if(ok1){check(c.prepare_q8_fp32_rows8());a.multiply(xx,aa);b.multiply(xx,bb);c.multiply(xx,cc);for(int k=0;k<9;++k){check(aa[k]==bb[k]);check(cc[k]==ccref[k]);}check(aa[0]!=cc[0]);
                a.clear_q8_fp32_rows8();b.multiply(xx,bb);for(int k=0;k<9;++k)check(aa[k]==bb[k]);}
        }
        // File-backed expert row slices preserve byte-level projection results
        // for every supported quantized type, offsets, batch tiles and cache hits.
        {std::mt19937 gen(731);for(int type:{2,6,7,8,11,12,13,14,20,23}){
            const std::size_t block=((type>=11 && type<=14) || type==23)?256:32;
            const std::size_t bs=type==2 || type==20?18:type==6?22:type==7?24:type==8?34:type==11?110:type==12?144:type==13?176:type==23?136:210;
            const std::size_t cols=block*2,rows=17;Bytes raw(rows*2*bs);for(auto& b:raw)b=std::uint8_t(gen());
            for(std::size_t b=0;b<rows*2;++b){auto* q=raw.data()+b*bs;
                if(type==11){q[108]=0;q[109]=0x38;}else if(type==14){q[208]=0;q[209]=0x38;}
                else {q[0]=0;q[1]=0x38;if(type==7 || type==12 || type==13){q[2]=0;q[3]=0x38;}}}
            {std::ofstream f(path,std::ios::binary|std::ios::trunc);Bytes prefix(13,9);f.write(reinterpret_cast<const char*>(prefix.data()),prefix.size());f.write(reinterpret_cast<const char*>(raw.data()),raw.size());check(bool(f));}
            auto td=make(type,cols,rows,raw);engine::cpu::Matrix resident(td);auto cache=std::make_shared<engine::cpu::ExpertFileCache>(path,1<<20);td.bytes.clear();engine::cpu::Matrix disk(std::move(td),cache,13);
            for(std::size_t nt:{1u,2u,4u,8u}){std::vector<float> x(nt*cols),a(nt*3),b(nt*3);for(auto& v:x)v=float(int(gen()%201)-100)/99.f;
                resident.multiply_batch_rows(x.data(),a.data(),nt,1,3);disk.multiply_batch_rows(x.data(),b.data(),nt,1,3);check(a==b);}
            check(cache->stats().hits>=3 && cache->stats().resident_bytes<=1u<<20);
            // Quantization-block aligned vertical split of the input dimension.
            {std::vector<float>x(4*cols),left(4*block),right(4*block),full(4*3),a(4*3),b(4*3);
             for(auto& v:x)v=float(int(gen()%201)-100)/99.f;
             for(std::size_t t=0;t<4;++t){std::copy_n(x.data()+t*cols,block,left.data()+t*block);std::copy_n(x.data()+t*cols+block,block,right.data()+t*block);}
             resident.multiply_batch_rows(x.data(),full.data(),4,1,3);
             disk.prefetch_column_rows(1,3,0,block);disk.multiply_batch_column_rows(left.data(),a.data(),4,1,3,0,block);
             disk.multiply_batch_column_rows(right.data(),b.data(),4,1,3,block,block);
             for(std::size_t j=0;j<full.size();++j)check(std::isfinite(a[j]+b[j]) && std::abs((a[j]+b[j])-full[j])<0.01f+0.0002f*std::abs(full[j]));
             if(type==6 || type==7 || type==8 || type==12 || type==14 || type==20){
                 auto pack=[&](const std::vector<float>& v,std::size_t width){return type==7?engine::cpu::pack_ggml_q8_1_activations(v.data(),4,width):engine::cpu::pack_ggml_q8_activations(v.data(),4,width,type==12 || type==14);};
                 auto all=pack(x,cols),l=pack(left,block),r=pack(right,block);
                 resident.multiply_q8_rows(all.data(),full.data(),4,1,3);
                 disk.multiply_q8_split_rows(all.data(),a.data(),4,1,3,block);
                 for(std::size_t j=0;j<full.size();++j)check(a[j]==full[j]);
                 std::vector<float> full16(4*16),split16(4*16);
                 resident.multiply_q8_rows(all.data(),full16.data(),4,1,16);
                 disk.multiply_q8_split_rows(all.data(),split16.data(),4,1,16,block);
                 for(std::size_t j=0;j<full16.size();++j)check(split16[j]==full16[j]);
                 disk.multiply_q8_column_rows(l.data(),a.data(),4,1,3,0,block,true);
                 disk.multiply_q8_column_rows(r.data(),b.data(),4,1,3,block,block);
                 for(std::size_t j=0;j<full.size();++j)check(std::isfinite(a[j]+b[j]) && std::abs(a[j]+b[j]-full[j])<0.02f+0.0002f*std::abs(full[j]));
                 bool invalid_split=false;try{disk.multiply_q8_split_rows(all.data(),a.data(),4,1,3,block+1);}catch(const std::out_of_range&){invalid_split=true;}check(invalid_split);
                 invalid_split=false;try{disk.multiply_q8_split_rows(nullptr,a.data(),4,1,3,block);}catch(const std::invalid_argument&){invalid_split=true;}check(invalid_split);
                 bool bad=false;try{disk.multiply_q8_column_rows(l.data(),a.data(),4,1,3,1,block);}catch(const std::out_of_range&){bad=true;}check(bad);
             }
             bool badalign=false;try{disk.multiply_batch_column_rows(left.data(),a.data(),4,1,3,1,block);}catch(const std::out_of_range&){badalign=true;}check(badalign);}
        }}
        bad=false; try { engine::cpu::Matrix invalid(make(8,31,1,Bytes(34))); } catch(const std::invalid_argument&) { bad=true; } check(bad);
        bad=false; try { engine::cpu::Matrix invalid(make(15,256,1,Bytes(292))); } catch(const std::invalid_argument&) { bad=true; } check(bad);
        std::remove(path); std::cout << "tensor binding tests passed\n"; return 0;
    } catch(const std::exception& e) { std::remove(path); std::cerr << e.what() << '\n'; return 1; }
}

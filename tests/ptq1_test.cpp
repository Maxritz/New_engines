#include "engine/gguf.h"
#include "engine/quant.h"
#include "engine/tensor.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using Bytes=std::vector<std::uint8_t>;
static void require(bool v) { if(!v) throw std::runtime_error("PTQ1_0 test failed"); }
static void put(Bytes& b,std::uint64_t v,unsigned n){for(unsigned i=0;i<n;++i)b.push_back(std::uint8_t(v>>(8*i)));}
static void str(Bytes& b,const char* s){std::string a(s);put(b,a.size(),8);b.insert(b.end(),a.begin(),a.end());}
// Independent integer radix-3 encoder: expected values are generated before encoding.
static Bytes pack(const std::vector<int>& v) {
    require(v.size()==128);Bytes b(28);std::size_t start=0;
    for(std::size_t stage=0;stage<2;++stage){const std::size_t width=stage?8:16,offset=stage?16:0;
        for(std::size_t j=0;j<width;++j){unsigned code=0;for(std::size_t k=0;k<5;++k)code=code*3+unsigned(v[start+k*width+j]+1);b[offset+j]=std::uint8_t((code*256+242)/243);}
        start+=width*5;
    }
    for(std::size_t j=0;j<2;++j){unsigned code=0;for(std::size_t k=0;k<4;++k)code=code*3+unsigned(v[start+k*2+j]+1);code*=3;b[24+j]=std::uint8_t((code*256+242)/243);}
    b[26]=0;b[27]=0x38;return b; // scale 0.5
}
int main(){const char* file="ptq1_fixture.tmp";try {
    constexpr std::size_t cols=256,rows=3;Bytes raw;std::vector<float> expected(rows*cols);
    for(std::size_t r=0;r<rows;++r)for(std::size_t b=0;b<2;++b){std::vector<int> values(128);for(std::size_t i=0;i<128;++i){values[i]=int((i*7+r*13+b*19+i/5)%3)-1;expected[r*cols+b*128+i]=values[i]*.5f;}auto block=pack(values);raw.insert(raw.end(),block.begin(),block.end());}
    for(std::size_t b=0;b<rows*2;++b){float out[128];require(engine::cpu::dequant_ptq1_0_block(raw.data()+28*b,out));for(std::size_t i=0;i<128;++i)require(out[i]==expected[b*128+i]);}
    require(!engine::cpu::dequant_ptq1_0_block(nullptr,nullptr));
    Bytes f={'G','G','U','F'};put(f,3,4);put(f,1,8);put(f,0,8);str(f,"weight");put(f,2,4);put(f,cols,8);put(f,rows,8);put(f,143,4);put(f,0,8);while(f.size()%32)f.push_back(0);f.insert(f.end(),raw.begin(),raw.end());
    {std::ofstream out(file,std::ios::binary);out.write(reinterpret_cast<const char*>(f.data()),f.size());require(bool(out));}
    auto meta=engine::gguf::inspect(file);require(meta.tensors.size()==1 && meta.tensors[0].byte_size==raw.size());require(std::string(engine::gguf::tensor_type_name(143))=="PTQ1_0");
    engine::cpu::Matrix m(engine::gguf::read_tensor(file,"weight",raw.size()));require(m.column_block()==128);
    std::vector<float> inputs(cols*3),out(rows*3),row(cols);for(std::size_t i=0;i<inputs.size();++i)inputs[i]=float(int(i%29)-14)/17.f;
    m.multiply_batch(inputs.data(),out.data(),3);
    for(std::size_t r=0;r<rows;++r){m.row(r,row.data());for(std::size_t c=0;c<cols;++c)require(row[c]==expected[r*cols+c]);for(std::size_t t=0;t<3;++t){double ref=0;for(std::size_t c=0;c<cols;++c)ref+=double(expected[r*cols+c])*inputs[t*cols+c];require(std::abs(out[t*rows+r]-ref)<1e-4);}}
    float part[6];m.multiply_batch_rows(inputs.data(),part,3,1,2);for(std::size_t t=0;t<3;++t)for(std::size_t r=0;r<2;++r)require(part[t*2+r]==out[t*rows+r+1]);
    auto packed=engine::cpu::pack_ggml_q8_activations(inputs.data(),3,cols,false);float q8out[rows*3];
    require(m.supports_q8_activations());m.multiply_q8(packed.data(),q8out,3);
    for(std::size_t t=0;t<3;++t)for(std::size_t r=0;r<rows;++r){double ref=0;for(std::size_t j=0;j<cols;++j){const auto& block=packed[t*(cols/32)+j/32];ref+=double(expected[r*cols+j])*block.scale*block.values[j%32];}require(std::abs(q8out[t*rows+r]-ref)<1e-4);}
    // Exercise signed Q8 extremes, including -128, for the SIMD dot path.
    auto extremes=packed;for(auto& block:extremes)for(auto& value:block.values)value=-128;
    m.multiply_q8(extremes.data(),q8out,3);for(std::size_t t=0;t<3;++t)for(std::size_t r=0;r<rows;++r){double ref=0;for(std::size_t j=0;j<cols;++j){const auto& block=extremes[t*(cols/32)+j/32];ref+=double(expected[r*cols+j])*block.scale*block.values[j%32];}require(std::abs(q8out[t*rows+r]-ref)<1e-4);}
    // Q6_K x Q8_K includes negative 128 activations and rejects malformed scale groups.
    {Bytes bytes(210);for(std::size_t i=0;i<208;++i)bytes[i]=std::uint8_t(i*53+17);bytes[208]=0;bytes[209]=0x38;
     engine::gguf::Tensor desc{};desc.type=14;desc.dimensions={256,1};desc.byte_size=bytes.size();engine::cpu::Matrix q6({desc,bytes});
     std::vector<engine::cpu::Q8ActivationBlock> acts(8);for(std::size_t i=0;i<8;++i){acts[i].scale=.25f;for(std::size_t j=0;j<32;++j)acts[i].values[j]=(i+j)%2?-128:127;}
     float got=0,vals[256];require(engine::cpu::dequant_k_block(14,bytes.data(),vals));q6.multiply_q8(acts.data(),&got,1);double ref=0;for(std::size_t i=0;i<256;++i)ref+=double(vals[i])*acts[i/32].scale*acts[i/32].values[i%32];require(std::abs(got-ref)<1e-4);
     acts[7].scale=.5f;got=19;require(!engine::cpu::gemm_q8_activations(14,bytes.data(),acts.data(),&got,1,256,1)&&got==19);
    }
    float untouched=19;require(!engine::cpu::gemm_q8_activations(143,raw.data(),packed.data(),&untouched,1,32,1) && untouched==19);
    float sliced[2];m.multiply_batch_column_rows(inputs.data()+128,sliced,1,1,2,128,128);
    for(std::size_t r=0;r<2;++r){double ref=0;for(std::size_t c=0;c<128;++c)ref+=double(expected[(r+1)*cols+128+c])*inputs[128+c];require(std::abs(sliced[r]-ref)<1e-4);}
    bool bad=false;try{m.multiply_batch_column_rows(inputs.data(),sliced,1,0,1,1,128);}catch(const std::out_of_range&){bad=true;}require(bad);
    auto invalid=engine::gguf::read_tensor(file,"weight",raw.size());invalid.descriptor.dimensions[0]=255;bad=false;try{engine::cpu::Matrix nope(std::move(invalid));}catch(const std::invalid_argument&){bad=true;}require(bad);
    float v=123;require(!engine::cpu::gemv_ptq1_0(raw.data(),inputs.data(),&v,1,127)&&v==123);require(!engine::cpu::gemv_ptq1_0(raw.data(),inputs.data(),&v,std::numeric_limits<std::size_t>::max(),256));require(engine::cpu::gemv_ptq1_0(nullptr,nullptr,&v,1,0)&&v==0);
    std::remove(file);std::cout<<"PTQ1_0 GGUF and matrix tests passed\n";return 0;
}catch(const std::exception& e){std::remove(file);std::cerr<<e.what()<<'\n';return 1;}}

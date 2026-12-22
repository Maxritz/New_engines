#include "engine/quant.h"
#include "engine/cpu.h"
#include <cmath>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <random>
#include <limits>
#include <vector>

int main() {
    const auto features=engine::cpu::cpu_features();
    const char* expected_backend=features.avx2 && features.fma ?
        (features.f16c ? "avx2-fma-f16c" : "avx2-fma-software-fp16") : "scalar";
    if(std::strcmp(engine::cpu::q5_batch4_backend_name(),expected_backend)!=0) return 1;

    constexpr std::size_t rows = 3, cols = 64, blocks = cols / 32;
    std::vector<float> x(cols), y(rows), expected(rows);
    for (std::size_t i = 0; i < cols; ++i) x[i] = float(int(i % 11) - 5) / 7;
    for (bool q4 : {false, true}) {
        const std::size_t stride = q4 ? 18 : 34;
        std::vector<std::uint8_t> a(rows * blocks * stride);
        for (std::size_t r = 0; r < rows; ++r) {
            double sum = 0;
            for (std::size_t b = 0; b < blocks; ++b) {
                auto* p = &a[(r * blocks + b) * stride];
                // Binary16: 0.5 and -2.0, different scales in adjacent blocks.
                p[0] = 0; p[1] = b ? 0xc0 : 0x38;
                const float scale = b ? -2.f : .5f;
                if (q4) {
                    for (std::size_t j = 0; j < 16; ++j) {
                        int lo = int((r * 7 + j) % 16), hi = int((r + j * 3) % 16);
                        p[2+j] = std::uint8_t(lo | (hi << 4));
                        sum += double(scale) * (lo-8) * x[b*32+j];
                        sum += double(scale) * (hi-8) * x[b*32+j+16];
                    }
                } else {
                    for (std::size_t j = 0; j < 32; ++j) {
                        int v = int((r*37+j*13)%256)-128;
                        p[2+j] = std::uint8_t(v & 255);
                        sum += double(scale) * v * x[b*32+j];
                    }
                }
            }
            expected[r] = float(sum);
        }
        auto fn = q4 ? engine::cpu::gemv_q4_0_scalar : engine::cpu::gemv_q8_0_scalar;
        if (!fn(a.data(), x.data(), y.data(), rows, cols)) return 1;
        for (std::size_t r = 0; r < rows; ++r)
            if (std::abs(y[r]-expected[r]) > 1e-3f) { std::cerr << "quantized GEMV mismatch\n"; return 1; }
        y[0] = 123;
        if (fn(a.data(), x.data(), y.data(), rows, 33) || y[0] != 123) { std::cerr << "invalid columns accepted\n"; return 1; }
        if (!fn(nullptr, nullptr, y.data(), rows, 0) || y[0] != 0) return 1;
    }
    // Compare dispatch and scalar over varied shapes, scales and unaligned blocks.
    std::mt19937 random(42);
    for (bool q4 : {false,true}) for (std::size_t nr : {std::size_t(1),std::size_t(7)})
        for (std::size_t nc : {std::size_t(32),std::size_t(64),std::size_t(256),std::size_t(1024)}) {
            const auto stride=q4?18u:34u;
            std::vector<std::uint8_t> data(nr*(nc/32)*stride);
            std::vector<float> xx(nc), scalar(nr), simd(nr);
            for(auto& v:xx) v=float(int(random()%101)-50)/50;
            for(std::size_t b=0;b<nr*(nc/32);++b) {
                auto* p=data.data()+b*stride;
                p[0]=std::uint8_t(random()); p[1]=std::uint8_t(0x30|(random()%12));
                for(std::size_t i=2;i<stride;++i) p[i]=std::uint8_t(random());
            }
            auto ref=q4?engine::cpu::gemv_q4_0_scalar:engine::cpu::gemv_q8_0_scalar;
            auto opt=q4?engine::cpu::gemv_q4_0:engine::cpu::gemv_q8_0;
            if(!ref(data.data(),xx.data(),scalar.data(),nr,nc) || !opt(data.data(),xx.data(),simd.data(),nr,nc)) return 1;
            for(std::size_t r=0;r<nr;++r) if(std::abs(scalar[r]-simd[r])>0.003f+0.0001f*std::abs(scalar[r])) {
                std::cerr << "SIMD mismatch q4="<<q4<<" rows="<<nr<<" cols="<<nc<<"\n"; return 1;
            }
            float untouched=12;
            if(opt(data.data(),xx.data(),&untouched,nr,33) || untouched!=12) return 1;
            if(opt(data.data(),xx.data(),&untouched,std::numeric_limits<std::size_t>::max(),64)) return 1;
            if(!opt(nullptr,nullptr,&untouched,1,0) || untouched!=0) return 1;
        }
    for (std::size_t nr : {std::size_t(1),std::size_t(9)}) for (std::size_t nc : {std::size_t(32),std::size_t(96),std::size_t(288),std::size_t(1024)}) {
        constexpr std::size_t stride=18;
        std::vector<std::uint8_t> data(nr*(nc/32)*stride);
        std::vector<float> xx(nc), ref(nr), got(nr);
        for(auto& v:xx) v=float(int(random()%101)-50)/50;
        for(std::size_t b=0;b<nr*(nc/32);++b) {
            auto* p=data.data()+b*stride; p[0]=std::uint8_t(random());
            p[1]=std::uint8_t(0x30 | (random()%12) | ((b%2)?0x80:0));
            for(std::size_t j=2;j<stride;++j) p[j]=std::uint8_t(random());
        }
        if(!engine::cpu::gemv_iq4_nl_scalar(data.data(),xx.data(),ref.data(),nr,nc) ||
           !engine::cpu::gemv_iq4_nl(data.data(),xx.data(),got.data(),nr,nc)) return 1;
        for(std::size_t i=0;i<nr;++i) if(std::abs(ref[i]-got[i])>0.003f+0.0001f*std::abs(ref[i])) {
            std::cerr<<"IQ4_NL SIMD mismatch\n"; return 1;
        }
        float untouched=9;
        if(engine::cpu::gemv_iq4_nl(data.data(),xx.data(),&untouched,nr,33) || untouched!=9) return 1;
        if(engine::cpu::gemv_iq4_nl(data.data(),xx.data(),&untouched,std::numeric_limits<std::size_t>::max(),64)) return 1;
        if(!engine::cpu::gemv_iq4_nl(nullptr,nullptr,&untouched,1,0) || untouched!=0) return 1;
    }
    for (std::size_t nr : {std::size_t(1),std::size_t(7)}) for (std::size_t nc : {std::size_t(256),std::size_t(768),std::size_t(1024)}) {
        constexpr std::size_t stride=144;
        std::vector<std::uint8_t> data(nr*(nc/256)*stride);
        std::vector<float> xx(nc),ref(nr),got(nr);
        for(auto& v:xx) v=float(int(random()%101)-50)/50;
        for(std::size_t b=0;b<nr*(nc/256);++b) {
            auto* p=data.data()+b*stride;for(std::size_t j=0;j<stride;++j)p[j]=std::uint8_t(random());
            p[1]=std::uint8_t(0x30|(random()%12)|((b%2)?0x80:0));
            p[3]=std::uint8_t(0x30|(random()%12)|((b%3)?0x80:0));
        }
        if(!engine::cpu::gemv_q4_k_scalar(data.data(),xx.data(),ref.data(),nr,nc) ||
           !engine::cpu::gemv_q4_k(data.data(),xx.data(),got.data(),nr,nc)) return 1;
        for(std::size_t i=0;i<nr;++i) if(std::abs(ref[i]-got[i])>0.02f+0.0002f*std::abs(ref[i])) {
            std::cerr<<"Q4_K SIMD mismatch\n";return 1;
        }
        float untouched=9;
        if(engine::cpu::gemv_q4_k(data.data(),xx.data(),&untouched,nr,255) || untouched!=9) return 1;
        if(engine::cpu::gemv_q4_k(data.data(),xx.data(),&untouched,std::numeric_limits<std::size_t>::max(),512)) return 1;
        if(!engine::cpu::gemv_q4_k(nullptr,nullptr,&untouched,1,0) || untouched!=0) return 1;
    }
    for(int type:{13,14})for(std::size_t nr:{std::size_t(1),std::size_t(7)})for(std::size_t nc:{std::size_t(256),std::size_t(768),std::size_t(1024)}) {
        const auto bytes=type==13?176u:210u;std::vector<std::uint8_t> data(nr*(nc/256)*bytes+1);std::vector<float> xx(nc),ref(nr),got(nr);
        for(auto& v:xx)v=float(int(random()%101)-50)/50;auto* p=data.data()+1;
        for(std::size_t b=0;b<nr*(nc/256);++b){auto* q=p+b*bytes;for(std::size_t j=0;j<bytes;++j)q[j]=std::uint8_t(random());const auto scale=type==13?0:208;q[scale+1]=std::uint8_t(0x30|(random()%12)|((b%2)?0x80:0));if(type==13)q[3]=std::uint8_t(0x30|(random()%12)|((b%3)?0x80:0));}
        auto scalar=type==13?engine::cpu::gemv_q5_k_scalar:engine::cpu::gemv_q6_k_scalar;auto fast=type==13?engine::cpu::gemv_q5_k:engine::cpu::gemv_q6_k;
        if(!scalar(p,xx.data(),ref.data(),nr,nc)||!fast(p,xx.data(),got.data(),nr,nc))return 1;
        for(std::size_t j=0;j<nr;++j)if(std::abs(ref[j]-got[j])>0.1f+0.0005f*std::abs(ref[j])){std::cerr<<"K SIMD mismatch type="<<type<<" ref="<<ref[j]<<" got="<<got[j]<<"\n";return 1;}
        float v=9;if(fast(p,xx.data(),&v,nr,255)||v!=9||fast(p,xx.data(),&v,std::numeric_limits<std::size_t>::max(),512))return 1;
        if(!fast(nullptr,nullptr,&v,1,0)||v!=0)return 1;
    }
    // Exercise F16C dispatch with signed zero, subnormal and normal Q6_K
    // scales (including an intentionally unaligned weight address).
    for(std::uint16_t h : {std::uint16_t(0),std::uint16_t(0x8000),std::uint16_t(1),
                           std::uint16_t(0x83ff),std::uint16_t(0x0400),std::uint16_t(0xbc00)}) {
        std::vector<std::uint8_t> weights(211,0);auto* p=weights.data()+1;
        for(std::size_t j=0;j<208;++j)p[j]=std::uint8_t((j*71+11)&255);
        p[208]=std::uint8_t(h);p[209]=std::uint8_t(h>>8);
        std::vector<float> input(256);for(std::size_t j=0;j<input.size();++j)input[j]=float(int(j%17)-8)/9.f;
        float ref=0,got=0;
        if(!engine::cpu::gemv_q6_k_scalar(p,input.data(),&ref,1,256)||
           !engine::cpu::gemv_q6_k(p,input.data(),&got,1,256)||
           std::abs(ref-got)>0.0001f+0.0001f*std::abs(ref)) {
            std::cerr<<"Q6_K scale conversion mismatch h="<<h<<" ref="<<ref<<" got="<<got<<"\n";return 1;
        }
    }
    for(bool affine : {false,true}) for(std::size_t nr : {std::size_t(1),std::size_t(7)})
      for(std::size_t nc : {std::size_t(32),std::size_t(96),std::size_t(288),std::size_t(1024)}) {
        const std::size_t stride=affine?24:22;
        std::vector<std::uint8_t> data(nr*(nc/32)*stride); std::vector<float> xx(nc),ref(nr),got(nr);
        for(auto& v:xx)v=float(int(random()%101)-50)/50;
        for(std::size_t b=0;b<nr*(nc/32);++b) {
            auto* p=data.data()+b*stride; for(std::size_t j=0;j<stride;++j)p[j]=std::uint8_t(random());
            p[1]=std::uint8_t(0x30|(random()%12)|((b%2)?0x80:0));
            if(affine)p[3]=std::uint8_t(0x30|(random()%12)|((b%3)?0x80:0));
        }
        auto scalar=affine?engine::cpu::gemv_q5_1_scalar:engine::cpu::gemv_q5_0_scalar;
        auto fast=affine?engine::cpu::gemv_q5_1:engine::cpu::gemv_q5_0;
        if(!scalar(data.data(),xx.data(),ref.data(),nr,nc)||!fast(data.data(),xx.data(),got.data(),nr,nc))return 1;
        for(std::size_t i=0;i<nr;++i) if(std::abs(ref[i]-got[i])>0.003f+0.0002f*std::abs(ref[i])) {
            std::cerr<<"Q5 SIMD mismatch\n";return 1;
        }
        float untouched=9;
        if(fast(data.data(),xx.data(),&untouched,nr,33)||untouched!=9) return 1;
        if(fast(data.data(),xx.data(),&untouched,std::numeric_limits<std::size_t>::max(),64)) return 1;
        if(!fast(nullptr,nullptr,&untouched,1,0)||untouched!=0)return 1;
    }
    for(std::size_t nr:{std::size_t(1),std::size_t(7),std::size_t(32)}) for(std::size_t nc:{std::size_t(32),std::size_t(288),std::size_t(768)}) {
        std::vector<std::uint8_t> data(nr*(nc/32)*18); std::vector<float> x(nc*2),got(nr*2),ref(nr*2);
        for(auto& v:x) v=float(int(random()%101)-50)/50;
        for(std::size_t b=0;b<nr*(nc/32);++b){auto* p=data.data()+b*18;for(int j=0;j<18;++j)p[j]=std::uint8_t(random());p[1]=std::uint8_t(0x30|(random()%12)|((b%2)?0x80:0));}
        if(!engine::cpu::gemv2_iq4_nl(data.data(),x.data(),got.data(),nr,nc))return 1;
        for(std::size_t t=0;t<2;++t) if(!engine::cpu::gemv_iq4_nl_scalar(data.data(),x.data()+t*nc,ref.data()+t*nr,nr,nc))return 1;
        for(std::size_t j=0;j<2*nr;++j) if(std::abs(got[j]-ref[j])>0.003f+0.0001f*std::abs(ref[j])) {std::cerr<<"IQ4 pair mismatch\n";return 1;}
        float unchanged[2]={9,9};
        if(engine::cpu::gemv2_iq4_nl(data.data(),x.data(),unchanged,nr,33)||unchanged[0]!=9||unchanged[1]!=9)return 1;
        if(engine::cpu::gemv2_iq4_nl(data.data(),x.data(),unchanged,std::numeric_limits<std::size_t>::max(),64))return 1;
        if(!engine::cpu::gemv2_iq4_nl(nullptr,nullptr,unchanged,1,0)||unchanged[0]!=0||unchanged[1]!=0)return 1;
    }
    for(std::size_t nr:{std::size_t(1),std::size_t(7),std::size_t(32)}) for(std::size_t nc:{std::size_t(256),std::size_t(768),std::size_t(1024)}) {
        std::vector<std::uint8_t> data(nr*(nc/256)*144);std::vector<float> x(nc*2),got(nr*2),ref(nr*2);
        for(auto& v:x)v=float(int(random()%101)-50)/50;
        for(std::size_t b=0;b<nr*(nc/256);++b){auto* p=data.data()+b*144;for(int j=0;j<144;++j)p[j]=std::uint8_t(random());p[1]=std::uint8_t(0x30|(random()%12)|((b%2)?0x80:0));p[3]=std::uint8_t(0x30|(random()%12)|((b%3)?0x80:0));}
        if(!engine::cpu::gemv2_q4_k(data.data(),x.data(),got.data(),nr,nc))return 1;
        for(std::size_t t=0;t<2;++t)if(!engine::cpu::gemv_q4_k_scalar(data.data(),x.data()+t*nc,ref.data()+t*nr,nr,nc))return 1;
        for(std::size_t j=0;j<2*nr;++j)if(std::abs(got[j]-ref[j])>0.02f+0.0002f*std::abs(ref[j])) {std::cerr<<"Q4_K pair mismatch\n";return 1;}
        float unchanged[2]={9,9};if(engine::cpu::gemv2_q4_k(data.data(),x.data(),unchanged,nr,255)||unchanged[0]!=9||unchanged[1]!=9)return 1;
        if(engine::cpu::gemv2_q4_k(data.data(),x.data(),unchanged,std::numeric_limits<std::size_t>::max(),512))return 1;
        if(!engine::cpu::gemv2_q4_k(nullptr,nullptr,unchanged,1,0)||unchanged[0]!=0||unchanged[1]!=0)return 1;
    }
    for(bool affine:{false,true}) for(std::size_t nr:{std::size_t(1),std::size_t(7),std::size_t(32)}) for(std::size_t nc:{std::size_t(32),std::size_t(288),std::size_t(768)}) {
        const auto stride=affine?24u:22u; std::vector<std::uint8_t> data(nr*(nc/32)*stride);std::vector<float> x(nc*2),got(nr*2),ref(nr*2);
        for(auto& v:x)v=float(int(random()%101)-50)/50;
        for(std::size_t b=0;b<nr*(nc/32);++b){auto* p=data.data()+b*stride;for(std::size_t j=0;j<stride;++j)p[j]=std::uint8_t(random());p[1]=std::uint8_t(0x30|(random()%12)|((b%2)?0x80:0));if(affine)p[3]=std::uint8_t(0x30|(random()%12)|((b%3)?0x80:0));}
        auto pair=affine?engine::cpu::gemv2_q5_1:engine::cpu::gemv2_q5_0;
        auto scalar=affine?engine::cpu::gemv_q5_1_scalar:engine::cpu::gemv_q5_0_scalar;
        if(!pair(data.data(),x.data(),got.data(),nr,nc))return 1;
        for(std::size_t t=0;t<2;++t)if(!scalar(data.data(),x.data()+t*nc,ref.data()+t*nr,nr,nc))return 1;
        for(std::size_t j=0;j<nr*2;++j)if(std::abs(got[j]-ref[j])>0.003f+0.0002f*std::abs(ref[j])) {std::cerr<<"Q5 pair mismatch\n";return 1;}
        float out[2]={9,9};if(pair(data.data(),x.data(),out,nr,33)||out[0]!=9||out[1]!=9)return 1;
        if(pair(data.data(),x.data(),out,std::numeric_limits<std::size_t>::max(),64))return 1;
        if(!pair(nullptr,nullptr,out,1,0)||out[0]!=0||out[1]!=0)return 1;
    }
    for(std::size_t tile:{std::size_t(4),std::size_t(8)}) for(int type:{6,7,12,20})for(std::size_t nr:{std::size_t(1),std::size_t(7),std::size_t(31)})for(std::size_t nc:(type==12?std::vector<std::size_t>{256,768,1024}:std::vector<std::size_t>{32,288,768})) {
        auto block=type==12?256u:32u;auto stride=type==12?144u:type==20?18u:type==6?22u:24u;
        std::vector<std::uint8_t> data(nr*(nc/block)*stride);std::vector<float>x(tile*nc),got(tile*nr),ref(tile*nr);
        for(auto& v:x)v=float(int(random()%101)-50)/50;
        for(std::size_t b=0;b<nr*(nc/block);++b){auto* p=data.data()+b*stride;for(std::size_t j=0;j<stride;++j)p[j]=std::uint8_t(random());p[1]=std::uint8_t(0x30|(random()%12)|((b%2)?0x80:0));if(type==7 || type==12)p[3]=std::uint8_t(0x30|(random()%12)|((b%3)?0x80:0));}
        auto gemm=tile==4 ? (type==6?engine::cpu::gemm4_q5_0:type==7?engine::cpu::gemm4_q5_1:type==12?engine::cpu::gemm4_q4_k:engine::cpu::gemm4_iq4_nl) : (type==6?engine::cpu::gemm8_q5_0:type==7?engine::cpu::gemm8_q5_1:type==12?engine::cpu::gemm8_q4_k:engine::cpu::gemm8_iq4_nl);
        auto scalar=type==6?engine::cpu::gemv_q5_0_scalar:type==7?engine::cpu::gemv_q5_1_scalar:type==12?engine::cpu::gemv_q4_k_scalar:engine::cpu::gemv_iq4_nl_scalar;
        if(!gemm(data.data(),x.data(),got.data(),nr,nc))return 1;
        for(std::size_t t=0;t<tile;++t)if(!scalar(data.data(),x.data()+t*nc,ref.data()+t*nr,nr,nc))return 1;
        for(std::size_t j=0;j<tile*nr;++j)if(std::abs(got[j]-ref[j])>(type==12?0.02f:0.003f)+0.0003f*std::abs(ref[j])){std::cerr<<"GEMM mismatch type="<<type<<"\n";return 1;}
        float unchanged[8]={9,9,9,9,9,9,9,9}; if(gemm(data.data(),x.data(),unchanged,nr,block-1)||unchanged[0]!=9)return 1;
        if(gemm(data.data(),x.data(),unchanged,std::numeric_limits<std::size_t>::max(),block))return 1;
        if(!gemm(nullptr,nullptr,unchanged,1,0)||unchanged[0]!=0||unchanged[tile-1]!=0)return 1;
    }
    // Q5 GEMM4 dispatch versus scalar for unaligned rows and extreme finite
    // binary16 scales, including signed zero and subnormals.
    for (bool affine : {false, true}) for (unsigned half : {0u, 0x8000u, 1u, 0x03ffu, 0x0400u, 0x3c00u, 0xbc00u, 0x7bffu}) {
        const std::size_t rows=3, cols=64, stride=affine?24:22;
        std::vector<std::uint8_t> storage(1+rows*(cols/32)*stride,0x65);
        auto* weights=storage.data()+1;
        for(std::size_t b=0;b<rows*(cols/32);++b) {
            auto* p=weights+b*stride; p[0]=half&255; p[1]=half>>8;
            if(affine){p[2]=half&255;p[3]=half>>8;}
        }
        std::vector<float> x(4*cols),actual(4*rows),reference(4*rows);
        for(std::size_t i=0;i<x.size();++i)x[i]=float(int(i%13)-6)/16;
        auto batch=affine?engine::cpu::gemm4_q5_1:engine::cpu::gemm4_q5_0;
        auto scalar=affine?engine::cpu::gemv_q5_1_scalar:engine::cpu::gemv_q5_0_scalar;
        if(!batch(weights,x.data(),actual.data(),rows,cols))return 1;
        for(std::size_t i=0;i<4;++i)if(!scalar(weights,x.data()+i*cols,reference.data()+i*rows,rows,cols))return 1;
        for(std::size_t i=0;i<actual.size();++i)
            if(!std::isfinite(actual[i]) || std::abs(actual[i]-reference[i])>0.003f+0.0003f*std::abs(reference[i])) {
                std::cerr<<"Q5 GEMM4 scale mismatch half="<<half<<" affine="<<affine<<'\n';return 1;
            }
    }
    for(int type:{6,7,8,12,20})for(std::size_t rows:{std::size_t(1),std::size_t(7)})for(std::size_t cols:(type==12?std::vector<std::size_t>{256,768}:std::vector<std::size_t>{32,288}))for(std::size_t n:{std::size_t(1),std::size_t(2),std::size_t(3),std::size_t(4),std::size_t(7),std::size_t(8),std::size_t(9),std::size_t(15)}) {
        auto block=type==12?256u:32u,bytes=type==12?144u:type==20?18u:type==6?22u:type==7?24u:34u;
        std::vector<std::uint8_t> weights(rows*(cols/block)*bytes);std::vector<float>x(n*cols),out(n*rows),ref(n*rows);
        for(auto& v:x)v=float(int(random()%2001)-1000)/123.f;
        for(std::size_t b=0;b<rows*(cols/block);++b){auto* p=weights.data()+b*bytes;for(std::size_t j=0;j<bytes;++j)p[j]=std::uint8_t(random());p[1]=std::uint8_t(0x30|(random()%12)|((b%2)?0x80:0));if(type==12 || type==7)p[3]=std::uint8_t(0x30|(random()%12)|((b%3)?0x80:0));}
        auto packed=engine::cpu::pack_q8_activations(x.data(),n,cols);
        if(!engine::cpu::gemm_q8_activations(type,weights.data(),packed.data(),out.data(),rows,cols,n))return 1;
        std::vector<float> qx(n*cols);for(std::size_t b=0;b<packed.size();++b)for(std::size_t j=0;j<32;++j)qx[b*32+j]=packed[b].values[j]*packed[b].scale;
        for(std::size_t t=0;t<n;++t){auto fn=type==12?engine::cpu::gemv_q4_k_scalar:type==20?engine::cpu::gemv_iq4_nl_scalar:type==6?engine::cpu::gemv_q5_0_scalar:type==7?engine::cpu::gemv_q5_1_scalar:engine::cpu::gemv_q8_0_scalar;if(!fn(weights.data(),qx.data()+t*cols,ref.data()+t*rows,rows,cols))return 1;}
        for(std::size_t j=0;j<n*rows;++j)if(std::abs(out[j]-ref[j])>(type==12?0.08f:0.01f)+0.0005f*std::abs(ref[j])){std::cerr<<"Q8 activation mismatch type="<<type<<"\n";return 1;}
        float untouched=9;if(engine::cpu::gemm_q8_activations(type,weights.data(),packed.data(),&untouched,rows,cols-1,n)||untouched!=9)return 1;
    }
    { std::vector<float> x(32);for(int i=0;i<32;++i)x[i]=i%2?-127.f:127.f;
      auto p=engine::cpu::pack_q8_activations(x.data(),1,32);for(int i=0;i<32;++i)if(p[0].values[i]!=(i%2?-127:127))return 1;
      for(int trial=0;trial<100;++trial){for(auto& v:x)v=float(int(random()%20001)-10000)/123.f;auto packed=engine::cpu::pack_q8_activations(x.data(),1,32);float mx=0;for(float v:x)mx=std::max(mx,std::abs(v));int sum=0;for(int i=0;i<32;++i){int q=mx?int(std::round((x[i]/mx)*127.f)):0;if(q!=packed[0].values[i])return 1;sum+=q;}if(sum!=packed[0].sum)return 1;}
      std::fill(x.begin(),x.end(),std::numeric_limits<float>::denorm_min());p=engine::cpu::pack_q8_activations(x.data(),1,32);if(p[0].scale==0||p[0].values[0]!=127)return 1;
      bool bad=false;x[0]=std::numeric_limits<float>::infinity();try{(void)engine::cpu::pack_q8_activations(x.data(),1,32);}catch(const std::invalid_argument&){bad=true;}if(!bad)return 1;
      float out[2]={9,9};if(!engine::cpu::gemm_q8_activations(20,nullptr,nullptr,out,2,0,1)||out[0]!=0||out[1]!=0)return 1;
      if(engine::cpu::gemm_q8_activations(99,nullptr,nullptr,out,2,0,1))return 1;
    }
    // Smallest positive binary16 subnormal times the first Q8 weight.
    std::vector<std::uint8_t> block(34, 0); block[0] = 1; block[2] = 1;
    std::vector<float> ones(32, 1);
    if (!engine::cpu::gemv_q8_0_scalar(block.data(), ones.data(), y.data(), 1, 32) || y[0] != std::ldexp(1.0f, -24)) return 1;
    {
        std::vector<std::uint8_t> packed(110, 0);
        packed[109] = 0x38; // scale 0.5
        std::vector<float> input(256);
        double ref = 0;
        for (int j = 0; j < 256; ++j) {
            int group = j / 16, encoded_scale = (group * 7 + 3) % 64;
            int q = (j * 5 + j / 17) % 8 - 4;
            input[j] = float((j % 13) - 6) / 9;
            int scale_index = group % 8;
            if (j % 16 == 0) {
                packed[96 + scale_index] |= (encoded_scale & 15) << (group < 8 ? 0 : 4);
                packed[104 + group % 4] |= (encoded_scale >> 4) << (2 * (group / 4));
            }
            int h = j / 128, local = j % 128, chunk = local / 32, lane = local % 32;
            packed[32 + h * 32 + lane] |= (q & 3) << (2 * chunk);
            if (q >= 0) packed[lane] |= 1 << (h * 4 + chunk);
            ref += 0.5 * (encoded_scale - 32) * q * input[j];
        }
        if (!engine::cpu::gemv_q3_k_scalar(packed.data(), input.data(), y.data(), 1, 256) || std::abs(y[0] - ref) > .002) {
            std::cerr << "Q3_K GEMV mismatch\n"; return 1;
        }
        if (engine::cpu::gemv_q3_k_scalar(packed.data(), input.data(), y.data(), 1, 255)) return 1;
        // Random multi-row/multi-block comparison with the original per-value
        // indexing, including signed/subnormal/zero half scales.
        for(std::size_t rows:{1u,3u})for(std::size_t cols:{256u,768u})for(int trial=0;trial<16;++trial){
            std::vector<std::uint8_t> data(rows*(cols/256)*110);std::vector<float> in(cols),out(rows);
            for(auto& v:data)v=std::uint8_t(random());
            for(std::size_t k=0;k<data.size()/110;++k){auto* p=data.data()+k*110;p[108]=std::uint8_t(random());p[109]=std::uint8_t((random()%0x7b) | ((trial&1)?0x80:0));if(trial==0){p[108]=0;p[109]=0;}if(trial==1){p[108]=1;p[109]=0x80;}}
            for(auto& v:in)v=float(int(random()%2001)-1000)/123.f;
            if(!engine::cpu::gemv_q3_k_scalar(data.data(),in.data(),out.data(),rows,cols))return 1;
            for(std::size_t r=0;r<rows;++r){float expected=0;
                for(std::size_t b=0;b<cols/256;++b){const auto* p=data.data()+(r*(cols/256)+b)*110;float d=engine::cpu::fp16_to_fp32(p+108);
                    for(std::size_t j=0;j<256;++j){auto group=j/16;unsigned lo=(p[96+group%8]>>(group<8?0:4))&15,hi=(p[104+group%4]>>(2*(group/4)))&3;int scale=int(lo|(hi<<4))-32;auto h=j/128,chunk=(j%128)/32,lane=j%32;int q=int((p[32+h*32+lane]>>(2*chunk))&3)-((p[lane]&(1u<<(h*4+chunk)))?0:4);expected+=d*scale*q*in[b*256+j];}}
                if(out[r]!=expected){std::cerr<<"Q3_K reordered result mismatch\n";return 1;}
            }
        }
    }
    // IQ4_XS: signed six-bit per-32 scale and nonlinear nibble table.
    for(std::size_t rows:{1u,3u})for(std::size_t cols:{256u,768u})for(int trial=0;trial<16;++trial){
        constexpr int lut[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        std::vector<std::uint8_t> data(rows*(cols/256)*136);std::vector<float> x(cols),out(rows),decoded(256);
        for(auto& v:data)v=std::uint8_t(random());for(auto& v:x)v=float(int(random()%2001)-1000)/123.f;
        for(std::size_t k=0;k<data.size()/136;++k){auto* p=data.data()+k*136;p[1]=std::uint8_t((random()%0x7b)|((trial&1)?0x80:0));}
        if(!engine::cpu::gemv_iq4_xs_scalar(data.data(),x.data(),out.data(),rows,cols))return 1;
        for(std::size_t r=0;r<rows;++r){float sum=0;for(std::size_t b=0;b<cols/256;++b){const auto* p=data.data()+(r*(cols/256)+b)*136;const float d=engine::cpu::fp16_to_fp32(p);const unsigned hi=unsigned(p[2])|(unsigned(p[3])<<8);
            if(!engine::cpu::dequant_k_block(23,p,decoded.data()))return 1;
            for(std::size_t j=0;j<256;++j){auto group=j/32,lane=j%32;unsigned low=(p[4+group/2]>>(4*(group%2)))&15;int scale=int(low|(((hi>>(2*group))&3)<<4))-32;auto code=p[8+group*16+(lane%16)];const int q=lane<16?code&15:code>>4;const float ref=d*scale*lut[q];if(decoded[j]!=ref)return 1;sum+=ref*x[b*256+j];}}
            if(out[r]!=sum)return 1;
        }
        float untouched=1;if(engine::cpu::gemv_iq4_xs_scalar(data.data(),x.data(),&untouched,1,cols-1)||untouched!=1)return 1;
    }
    {
        float out[32]; std::uint8_t block[24]{};
        block[1]=0x3c; // d=1
        block[2]=1; block[6]=0x21; // Q5_0 high bit for index 0; low nibbles 1,2
        if (!engine::cpu::dequant_32_block(6,block,out) || out[0]!=1 || out[16]!=-14) return 1;
        std::fill(std::begin(block),std::end(block),0); block[1]=0x3c; block[3]=0x40; // d=1,m=2
        block[4]=1; block[8]=0x21;
        if (!engine::cpu::dequant_32_block(7,block,out) || out[0]!=19 || out[16]!=4) return 1;
        std::fill(std::begin(block),std::end(block),0); block[1]=0x3c; block[2]=0xf0;
        if (!engine::cpu::dequant_32_block(20,block,out) || out[0]!=-127 || out[16]!=113) return 1;
    }
    std::cout << "quantized GEMV tests passed\n";
}

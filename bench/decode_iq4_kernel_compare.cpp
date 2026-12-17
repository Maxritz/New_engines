#include "engine/gguf.h"
#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
using namespace engine::cpu;
int main(int argc,char**argv){if(argc!=2)return 2;for(auto name:{"blk.0.ffn_gate.weight","blk.0.ffn_up.weight"}){
 auto w=engine::gguf::read_tensor(argv[1],name,512ull<<20);if(w.descriptor.type!=20){std::cout<<name<<" type="<<w.descriptor.type<<" skipped\n";continue;}size_t cols=w.descriptor.dimensions[0],rows=w.descriptor.dimensions[1];std::vector<float>x(cols),a(rows),b(rows);for(size_t i=0;i<cols;++i)x[i]=std::sin(i*.031);gemv_iq4_nl(w.bytes.data(),x.data(),a.data(),rows,cols);gemv_iq4_nl_rows2(w.bytes.data(),x.data(),b.data(),rows,cols);float err=0;for(size_t i=0;i<rows;++i)err=std::max(err,std::abs(a[i]-b[i]));
 std::vector<double> t[2];for(int k=0;k<15;++k)for(int j=0;j<2;++j){int m=(k+j)%2;auto start=std::chrono::steady_clock::now();for(int i=0;i<100;++i){if(m)gemv_iq4_nl_rows2(w.bytes.data(),x.data(),b.data(),rows,cols);else gemv_iq4_nl(w.bytes.data(),x.data(),b.data(),rows,cols);}auto end=std::chrono::steady_clock::now();t[m].push_back(std::chrono::duration<double,std::milli>(end-start).count()/100);}for(int m=0;m<2;++m){auto z=t[m];std::sort(z.begin(),z.end());std::cout<<name<<" rows2="<<m<<" median_ms="<<z[7]<<" max_abs="<<err<<" samples=";for(auto v:t[m])std::cout<<v<<',';std::cout<<'\n';}
}}

#include "engine/gguf.h"
#include "engine/quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){try{
 if(argc!=2){std::cerr<<"usage: q4k_rows2_experiment MODEL\n";return 2;}
 auto w=engine::gguf::read_tensor(argv[1],"blk.0.ffn_down.weight",512ull<<20);if(w.descriptor.type!=12)throw std::runtime_error("not Q4_K");auto cols=w.descriptor.dimensions.at(0),rows=w.descriptor.dimensions.at(1);
 std::vector<float>x(cols),ref(rows),out(rows);for(std::size_t i=0;i<cols;++i)x[i]=std::sin(float(i)*.013f);auto q=engine::cpu::pack_ggml_q8_activations(x.data(),1,cols,true);
 auto call=[&](bool experiment){if(experiment){if(!engine::cpu::gemv_q4k_q8_rows2_experimental(w.bytes.data(),q.data(),out.data(),rows,cols))throw std::runtime_error("unsupported CPU");}else if(!engine::cpu::gemm_q8_activations(12,w.bytes.data(),q.data(),out.data(),rows,cols,1,true))throw std::runtime_error("invalid baseline");};
 call(false);ref=out;call(true);for(std::size_t i=0;i<rows;++i)if(out[i]!=ref[i])throw std::runtime_error("reduction differs");
 std::vector<double> times[2];for(int r=0;r<50;++r)for(int j=0;j<2;++j){int mode=(r+j)%2;auto t=Clock::now();for(int k=0;k<10;++k)call(mode);times[mode].push_back(std::chrono::duration<double,std::milli>(Clock::now()-t).count()/10);}
 for(int m=0;m<2;++m){auto sorted=times[m];std::sort(sorted.begin(),sorted.end());std::cout<<"rows="<<rows<<" cols="<<cols<<" experimental="<<m<<" median_ms="<<(sorted[24]+sorted[25])/2<<" samples=";for(double x:times[m])std::cout<<x<<',';std::cout<<'\n';}
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

// Q6_K head microbenchmark; all four token logits are produced. Loading,
// synthetic activation creation and warmup are excluded from timed intervals.
#include "engine/gguf.h"
#include "engine/tensor.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
int main(int argc,char** argv){try{
 if(argc!=2)throw std::invalid_argument("usage: q6_head_bench MODEL.gguf");
 auto meta=engine::gguf::inspect(argv[1]);std::string name="token_embd.weight";for(const auto& t:meta.tensors)if(t.name=="output.weight")name=t.name;
 engine::cpu::Matrix m(engine::gguf::read_tensor(argv[1],name,1ull<<32));if(m.type()!=14)throw std::runtime_error("head is not Q6_K");
 std::vector<float>x(4*m.cols()),y(4*m.rows()),ref(4*m.rows());for(std::size_t i=0;i<x.size();++i)x[i]=std::sin(float(i)*0.013f);
 m.multiply_batch(x.data(),ref.data(),4);engine::cpu::ThreadPool pool(2);
 auto run=[&]{pool.run(m.rows(),[&](std::size_t a,std::size_t b){if(!m.multiply_batch4_q6_rows_strided(x.data(),y.data()+a,a,b-a,m.rows()))throw std::runtime_error("Q6 batch kernel unavailable");});};
 run();double max=0;for(std::size_t i=0;i<y.size();++i)max=std::max(max,double(std::abs(y[i]-ref[i])));
 if(max!=0)throw std::runtime_error("strided and batch results differ");
 for(int i=0;i<2;++i)run();std::vector<double> samples;double checksum=0;
 for(int i=0;i<9;++i){auto a=std::chrono::steady_clock::now();run();auto b=std::chrono::steady_clock::now();samples.push_back(std::chrono::duration<double,std::milli>(b-a).count());checksum+=y[(std::size_t(i)*76543)%y.size()];}
 auto sorted=samples;std::sort(sorted.begin(),sorted.end());std::cout<<"rows="<<m.rows()<<" cols="<<m.cols()<<" tokens=4 threads=2 median_ms="<<sorted[4]<<" samples_ms=";for(auto v:samples)std::cout<<v<<',';std::cout<<" max_abs_strided_vs_batch="<<max<<" checksum="<<checksum<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

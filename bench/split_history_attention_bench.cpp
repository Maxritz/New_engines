// Paired kernel-only timing; does not establish end-to-end model speedup.
#include "engine/ops.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(){using namespace engine::cpu;try{for(std::size_t threads:{2u,4u})for(std::size_t len:{512u,4096u,16384u}){constexpr std::size_t dim=128,stride=160;ThreadPool pool(threads);std::vector<float> q(dim),k(len*stride),v(len*stride),out(dim),reference(dim);std::vector<double> scratch(len+dim),timings[2];for(std::size_t i=0;i<dim;++i)q[i]=float(int(i%11)-5)/5;for(std::size_t i=0;i<len*stride;++i){k[i]=float(int((i*7)%23)-11)/13;v[i]=float(int((i*11)%31)-15)/17;}
 auto run=[&](int mode){bool ok=mode?attention_split_history(q.data(),k.data(),v.data(),out.data(),len,dim,stride,pool):attention_strided(q.data(),k.data(),v.data(),out.data(),scratch.data(),len,dim,stride);if(!ok)throw std::runtime_error("attention failure");};run(0);reference=out;run(1);double error=0;for(std::size_t i=0;i<dim;++i)error=std::max(error,std::abs(double(out[i])-reference[i]));
 for(int warm=0;warm<2;++warm){run(0);run(1);}for(int round=0;round<9;++round)for(int j=0;j<2;++j){int mode=(round+j)%2;auto start=std::chrono::steady_clock::now();run(mode);auto end=std::chrono::steady_clock::now();timings[mode].push_back(std::chrono::duration<double,std::micro>(end-start).count());}
 for(int mode=0;mode<2;++mode){auto sorted=timings[mode];std::sort(sorted.begin(),sorted.end());std::cout<<"threads="<<threads<<" length="<<len<<" dim="<<dim<<" mode="<<(mode?"split":"strided")<<" median_us="<<sorted[sorted.size()/2]<<" samples_us=";for(auto t:timings[mode])std::cout<<t<<',';std::cout<<" max_abs="<<error<<'\n';}}
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

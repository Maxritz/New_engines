#include "engine/thread_pool.h"
#include "engine/trace.h"
#include <atomic>
#include <iostream>
#include <thread>
#include <chrono>
#include <stdexcept>
#include <vector>
int main(){
    try{
        bool bad=false;try{engine::cpu::ThreadPool invalid(0);}catch(const std::invalid_argument&){bad=true;}if(!bad)return 1;
        for(std::size_t spin:{std::size_t(0),std::size_t(512)}) for(std::size_t nthreads:{std::size_t(1),std::size_t(2),std::size_t(4)}){
            engine::cpu::ThreadPool pool(nthreads,spin);engine::cpu::Trace trace;pool.set_trace(&trace);std::vector<int> x(103);
            for(int round=0;round<200;++round){pool.run(x.size(),[&](std::size_t a,std::size_t b){for(auto i=a;i<b;++i)++x[i];});}
            for(auto v:x)if(v!=200)return 1;
            if(trace.entries[static_cast<std::size_t>(engine::cpu::TraceOp::PoolWait)].calls != (nthreads>1?200u:0u))return 1;
            pool.set_trace(nullptr);
            std::atomic<int> calls{0};pool.run(1,[&](std::size_t a,std::size_t b){if(a!=0 || b!=1)throw std::runtime_error("bad partition");++calls;});if(calls!=1)return 1;
            bad=false;try{pool.run(8,[](std::size_t a,std::size_t){if(a==0)throw std::runtime_error("test");});}catch(const std::runtime_error&){bad=true;}if(!bad)return 1;
            pool.run(x.size(),[&](std::size_t a,std::size_t b){for(auto i=a;i<b;++i)x[i]=0;});for(auto v:x)if(v!=0)return 1;
            for(int round=0;round<2000;++round){const std::size_t jobs=std::size_t(round%(x.size()+1));pool.run(jobs,[&](std::size_t a,std::size_t b){for(auto i=a;i<b;++i)++x[i];});if(round%333==0)std::this_thread::sleep_for(std::chrono::microseconds(200));}
            for(std::size_t i=0;i<x.size();++i){int expected=0;for(int r=0;r<2000;++r)if(i<std::size_t(r%(x.size()+1)))++expected;if(x[i]!=expected)return 1;}
        }
        std::cout<<"thread pool tests passed\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

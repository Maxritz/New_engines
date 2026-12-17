#include "engine/thread_pool.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv) {
    const std::size_t spin=argc>1?std::stoul(argv[1]):0;
    // n=2 ensures both partitions execute; an observable disjoint write prevents elimination.
    for(std::size_t threads : {std::size_t(1),std::size_t(2),std::size_t(4)}) {
        engine::cpu::ThreadPool pool(threads,spin); std::vector<std::size_t> counters(threads);
        auto task=[&](std::size_t a,std::size_t b){for(auto i=a;i<b;++i)++counters[i];};
        constexpr int rounds=9, iterations=2000;
        for(int i=0;i<100;++i)pool.run(threads,task);
        std::vector<double> times;
        for(int r=0;r<rounds;++r) {
            auto a=Clock::now();for(int i=0;i<iterations;++i)pool.run(threads,task);auto b=Clock::now();
            times.push_back(std::chrono::duration<double,std::micro>(b-a).count()/iterations);
        }
        auto sorted=times;std::sort(sorted.begin(),sorted.end());
        std::cout<<"threads="<<threads<<" spin="<<spin<<" no_op_dispatch_us="<<sorted[rounds/2]<<" samples_us=";
        for(auto x:times)std::cout<<x<<',';
        std::cout<<" calls_per_worker="<<counters[0]<<'\n';
    }
}

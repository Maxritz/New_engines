#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace paired_stats {
inline double median(std::vector<double> a) {
    if(a.empty())throw std::invalid_argument("empty sample");std::sort(a.begin(),a.end());const auto n=a.size();return n%2?a[n/2]:(a[n/2-1]+a[n/2])/2;
}
inline void report(const char* name,const std::vector<double>& baseline,const std::vector<double>& candidate,bool baseline_first_even=true) {
    if(baseline.size()!=candidate.size()||baseline.empty())throw std::invalid_argument("unpaired samples");
    std::vector<double> diff;std::size_t wins=0;for(std::size_t i=0;i<baseline.size();++i){diff.push_back(candidate[i]-baseline[i]);if(candidate[i]<baseline[i])++wins;}
    const double center=median(diff);std::vector<double> deviations;for(double v:diff)deviations.push_back(std::abs(v-center));
    // Fixed-seed paired bootstrap. Interval assumes pairs are independent;
    // temporal drift/autocorrelation in shared VMs can invalidate that assumption.
    std::uint64_t state=0x34a5f1378e5d9c2bULL;std::vector<double> estimates,sample(diff.size());estimates.reserve(4000);
    for(int b=0;b<4000;++b){for(auto& v:sample){state^=state>>12;state^=state<<25;state^=state>>27;v=diff[(state*2685821657736338717ULL)%diff.size()];}estimates.push_back(median(sample));}
    std::sort(estimates.begin(),estimates.end());
    std::vector<double> baseline_first,candidate_first;
    for(std::size_t i=0;i<diff.size();++i)(((i%2)==0)==baseline_first_even?baseline_first:candidate_first).push_back(diff[i]);
    const double first=median(baseline_first), second=candidate_first.empty()?first:median(candidate_first);
    std::cout<<"paired phase="<<name<<" n="<<diff.size()<<" baseline_ms="<<median(baseline)<<" candidate_ms="<<median(candidate)<<" median_candidate_minus_baseline_ms="<<center<<" paired_mad_ms="<<median(deviations)<<" iid_bootstrap95_ms="<<estimates[100]<<","<<estimates[3899]<<" baseline_first_median_ms="<<first<<" candidate_first_median_ms="<<second<<" order_balanced_delta_ms="<<(first+second)/2<<" candidate_faster="<<wins<<"/"<<diff.size()<<" differences_ms=";
    for(auto d:diff)std::cout<<d<<',';std::cout<<'\n';
}
}

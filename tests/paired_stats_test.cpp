#include "../bench/paired_stats.h"
#include <sstream>
#include <string>
int main(){
 if(paired_stats::median({7,1,3})!=3 || paired_stats::median({7,1,3,5})!=4)return 1;
 std::ostringstream out;auto* old=std::cout.rdbuf(out.rdbuf());
 paired_stats::report("order",{10,10,10,10},{11,12,11,12},false);
 std::cout.rdbuf(old);const auto s=out.str();
 if(s.find("baseline_first_median_ms=2 candidate_first_median_ms=1")==std::string::npos)return 2;
 bool threw=false;try{paired_stats::report("bad",{1,2},{1});}catch(const std::invalid_argument&){threw=true;}return threw?0:3;
}

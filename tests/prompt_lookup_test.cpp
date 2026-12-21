#include "engine/prompt_lookup.h"
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace engine::cpu;
static void check(bool x){if(!x)throw std::runtime_error("prompt lookup test failed");}
int main(){try{
 PromptLookupOptions o;o.min_ngram=2;o.max_ngram=3;o.max_draft=4;o.search_tokens=64;
 // Longest suffix and most recent occurrence, with bounded historical continuation.
 check(prompt_lookup_draft({1,2,3,4,1,2,3},o,4)==std::vector<std::int32_t>({4,1,2,3}));
 check(prompt_lookup_draft({1,2,8,1,2,9,1,2},o,4)==std::vector<std::int32_t>({9,1,2}));
 check(prompt_lookup_draft({1,2,3},o,4).empty());check(prompt_lookup_draft({1,2,1,2},o,0).empty());
 o.search_tokens=1;check(prompt_lookup_draft({1,2,3,4,1,2},o,2).empty());
 bool bad=false;try{auto invalid=o;invalid.min_ngram=0;prompt_lookup_draft({},invalid,0);}catch(const std::invalid_argument&){bad=true;}check(bad);
 bad=false;try{prompt_lookup_draft({},o,5);}catch(const std::invalid_argument&){bad=true;}check(bad);
 PromptLookupGovernor g(2);for(std::size_t i=0;i<3;++i){check(g.choose()==i);g.observe(i,1,(i+1)*10);check(g.observations(i)==1);}
 for(int i=0;i<12;++i)check(g.choose()==0);g.observe(2,9,1);check(g.choose()==2);
 bad=false;try{g.observe(3,1,1);}catch(const std::invalid_argument&){bad=true;}check(bad);
 bad=false;try{g.observe(0,0,1);}catch(const std::invalid_argument&){bad=true;}check(bad);
 bad=false;try{PromptLookupGovernor too_large(65);}catch(const std::invalid_argument&){bad=true;}check(bad);
 std::cout<<"Prompt lookup and governor tests passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

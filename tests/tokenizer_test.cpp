#include "engine/tokenizer.h"
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>
static void check(bool b) { if(!b) throw std::runtime_error("tokenizer test failed"); }
int main() {
 try {
    std::vector<std::string> t={"<unk>","<s>","</s>","\xe2\x96\x81","h","e","l","o","he","ll","hello","\xe2\x96\x81hello","hell"};
    std::vector<float> scores={0,0,0,0,0,0,0,0,2,3,4,5,3.5};
    std::vector<std::int32_t> types={2,3,3,1,1,1,1,1,1,1,1,1,1};
    for(int i=0;i<256;++i) { char b[7]; std::snprintf(b,sizeof(b),"<0x%02X>",i); t.emplace_back(b); scores.push_back(0); types.push_back(6); }
    engine::SpmTokenizer tok(t,scores,types,true,true,1,false,2);
    auto result=tok.encode("hello"); check(result==std::vector<std::int32_t>({1,11}));
    check(tok.decode(result)=="hello");
    result=tok.encode("hello X",false); check(tok.decode(result)=="hello X");
    result=tok.encode("\xc3\xa9",false); check(tok.decode(result)=="\xc3\xa9");
    check(tok.encode("")==std::vector<std::int32_t>({1})); check(tok.encode("",false).empty());
    bool bad=false; try { (void)tok.encode("\xc0\x80"); } catch(const std::invalid_argument&) { bad=true; } check(bad);
    bad=false; try { (void)tok.decode({-1}); } catch(const std::out_of_range&) { bad=true; } check(bad);
    std::cout << "SPM tokenizer tests passed\n"; return 0;
 } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

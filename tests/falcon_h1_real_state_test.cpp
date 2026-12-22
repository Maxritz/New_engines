// Optional real-file reset/snapshot/rollback regression for native Qwen3.5.
#include "engine/falcon_h1_model.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
static void check(bool x){if(!x)throw std::runtime_error("real Falcon H1 state mismatch");}
int main(int argc,char**argv){try{if(argc!=2)throw std::runtime_error("usage: falcon_h1_real_state_test MODEL");engine::cpu::FalconH1Model m(argv[1],16,2ull<<30);auto first=m.prefill({1,18});auto saved=m.snapshot();auto expected=m.decode(35);m.restore(saved);check(m.position()==2&&m.decode(35)==expected);m.restore(saved);auto cb=[](void*,const char* n,std::size_t layer,const float*,std::size_t){if(layer==5&&std::string(n)=="ssm_out")throw std::runtime_error("injected");};m.set_tensor_observer(cb);bool failed=false;try{m.decode(35);}catch(const std::runtime_error&){failed=true;}check(failed&&m.position()==2);m.set_tensor_observer(nullptr);check(m.decode(35)==expected);m.reset();check(m.position()==0);check(m.prefill({1,18})==first);std::cout<<"real model prefill, snapshot/replay, injected layer failure and reset passed\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

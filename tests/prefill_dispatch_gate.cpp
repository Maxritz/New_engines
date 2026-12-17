// Diagnostic build only: single-thread FP32-activation dispatch architecture gate.
#include "engine/llama_model.h"
#include "engine/tensor.h"
#include "engine/cpu.h"
#include <cstdint>
#include <algorithm>
#include <string>
#include <iostream>
#include <stdexcept>
#include <vector>
int main(int argc,char**argv){try{
 if(argc!=3){std::cerr<<"usage: prefill_dispatch_gate MODEL.gguf TOKEN_COUNT\n";return 2;}
 std::size_t parsed=0;const std::string text=argv[2];const int tokens=std::stoi(text,&parsed);if(parsed!=text.size() || tokens<4 || tokens>1048576 || tokens%4)throw std::invalid_argument("TOKEN_COUNT must be a multiple of 4 and at least 4");
 engine::cpu::LlamaModel m(argv[1],std::max(64,tokens),512ull<<20);m.set_threads(1);engine::cpu::BatchDispatchAudit a;engine::cpu::set_batch_dispatch_audit(&a);std::vector<std::int32_t> ids(tokens);for(int i=0;i<tokens;i++)ids[i]=1+(i*97+17)%(m.vocab_size()-1);auto output=m.prefill(ids);engine::cpu::set_batch_dispatch_audit(nullptr);
 if(output.empty())throw std::runtime_error("no logits");std::size_t calls=0,batched=0,vector=0;
 for(int t=0;t<32;t++){auto x=a.by_type[t];if(!x.calls)continue;calls+=x.calls;batched+=x.n8+x.n4;vector+=x.n2+x.n1;std::cout<<"type="<<t<<" calls="<<x.calls<<" batched_tile_tokens="<<x.n8+x.n4<<" gemv_or_two_token_fallback="<<x.n2+x.n1<<'\n';}
 std::cout<<"tokens="<<tokens<<" backend="<<engine::cpu::backend_name()<<" total_calls="<<calls<<" batched_tile_tokens="<<batched<<" gemv_or_two_token_fallback="<<vector<<'\n';
 // All dense projection types in this workload must use GEMM tiles; the final
 // token head and non-projection work are excluded. One-thread audit only.
 if(!calls || !batched || vector || std::string(engine::cpu::backend_name())!="avx2-fma"){std::cerr<<"GATE FAIL: prefill contains GEMV fallback or unsupported audit backend\n";return 1;}
 std::cout<<"GATE PASS: all observed prefill projection tokens used batched tiles\n";return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}}

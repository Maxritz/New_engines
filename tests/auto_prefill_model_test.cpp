// Optional real-model regression: automatic two-thread prefill vs explicit off.
#include "engine/llama_model.h"
#include "engine/gguf.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cstdlib>
// Weight cap for loading the model. Override with ENGINE_MAX_WEIGHT_MB=<MiB>.
static std::uint64_t weight_limit_mb(){const char* e=std::getenv("ENGINE_MAX_WEIGHT_MB");if(e){try{const std::uint64_t v=std::stoull(e);if(v>0)return v;}catch(...){}}return 2048;}
int main(int argc,char**argv){try{
 if(argc!=2)throw std::invalid_argument("usage: auto_prefill_model_test MODEL.gguf");
 auto meta=engine::gguf::inspect(argv[1]);std::string arch;bool expert=false;
 for(const auto& m:meta.metadata){if(m.key=="general.architecture")arch=std::get<std::string>(m.typed_value);if((m.key=="llama.expert_count" || m.key=="qwen3moe.expert_count") && std::get<std::uint64_t>(m.typed_value)>0)expert=true;}
 const bool dense_llama=arch=="llama" && !expert;
 for(std::size_t n:{15u,16u,17u,128u}){
  const std::uint64_t limit_mb=weight_limit_mb();
  engine::cpu::LlamaModel a(argv[1],256,limit_mb<<20),b(argv[1],256,limit_mb<<20);a.set_threads(2);b.set_threads(2);b.set_fused_ffn(false);
  engine::cpu::Trace trace;a.set_trace(&trace);std::vector<std::int32_t> tokens(n);for(std::size_t i=0;i<n;++i)tokens[i]=1+(i*97+17)%(a.vocab_size()-1);
  auto equal=[](const std::vector<float>& x,const std::vector<float>& y){return x.size()==y.size() && (x.empty() || std::memcmp(x.data(),y.data(),x.size()*sizeof(float))==0);};
  auto x=a.prefill(tokens),y=b.prefill(tokens);if(!equal(x,y))throw std::runtime_error("prefill logits differ");
  const bool used=trace.entries[static_cast<std::size_t>(engine::cpu::TraceOp::FfnFused)].calls>0;
  // MoE records its own fused FFN scope; it does not imply dense auto fusion.
  if(dense_llama && used!=(n>=16))throw std::runtime_error("unexpected fused scheduling");a.set_trace(nullptr);
  for(int i=0;i<32;++i){std::int32_t token=1+(i*131+23)%(a.vocab_size()-1);x=a.decode(token);y=b.decode(token);if(!equal(x,y))throw std::runtime_error("decode logits differ");}
  std::cout<<"prefill="<<n<<" decode=32 logits=byte-equal\n";
 }
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}

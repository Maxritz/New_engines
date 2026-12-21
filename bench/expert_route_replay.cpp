// Capture exact CPU model routes and replay expert byte ranges through the
// experimental file cache. This does NOT supply weights to model execution.
#include "engine/expert_file_cache.h"
#include "engine/gguf.h"
#include "engine/llama_model.h"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using namespace engine::cpu;
struct Event {std::size_t layer;std::vector<std::size_t> ids;};
static void capture(void* p,std::size_t layer,const std::size_t* ids,std::size_t n,std::size_t k){
 auto& events=*static_cast<std::vector<Event>*>(p);Event e{layer,std::vector<std::size_t>(ids,ids+n*k)};
 std::sort(e.ids.begin(),e.ids.end());e.ids.erase(std::unique(e.ids.begin(),e.ids.end()),e.ids.end());events.push_back(std::move(e));
}
int main(int argc,char**argv){try{
 if(argc!=4){std::cerr<<"usage: expert_route_replay MODEL CACHE_BYTES MAX_WEIGHT_BYTES\n";return 2;}
 const auto budget=std::stoull(argv[2]),weight_limit=std::stoull(argv[3]);if(budget>std::numeric_limits<std::size_t>::max())throw std::runtime_error("budget not representable");
 auto desc=engine::gguf::inspect(argv[1]);LlamaModel model(argv[1],256,weight_limit);model.set_threads(2);std::vector<Event> events;
 model.set_moe_route_observer(capture,&events);for(int i=0;i<4;++i)model.create_sequence(i);
 for(int tick=0;tick<4;++tick){std::vector<SequenceToken> req;for(int i=0;i<4;++i)req.push_back({std::uint64_t(i),std::int32_t(1+(tick*131+i*71+17)%(model.vocab_size()-1))});(void)model.decode_sequences(req);}
 if(events.empty())throw std::runtime_error("model did not emit MoE routes");
 ExpertFileCache cache(argv[1],static_cast<std::size_t>(budget));std::uint64_t hash=14695981039346656037ull;std::size_t ranges=0;
 for(const auto& e:events)for(auto expert:e.ids)for(const auto* suffix:{"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"}){
   const std::string name="blk."+std::to_string(e.layer)+"."+suffix;
   const auto it=std::find_if(desc.tensors.begin(),desc.tensors.end(),[&](const auto& t){return t.name==name;});
   if(it==desc.tensors.end() || it->dimensions.size()!=3 || expert>=it->dimensions[2] || !it->byte_size || it->byte_size%it->dimensions[2])throw std::runtime_error("invalid expert tensor layout");
   auto size=it->byte_size/it->dimensions[2];if(size>std::numeric_limits<std::size_t>::max())throw std::runtime_error("expert range too large");
   auto bytes=cache.read(desc.data_offset+it->offset+size*expert,static_cast<std::size_t>(size));for(auto b:bytes)hash=(hash^b)*1099511628211ull;++ranges;
 }
 const auto& s=cache.stats();std::cout<<"route_events="<<events.size()<<" unique_expert_ranges="<<ranges<<" fnv64="<<hash<<" hits="<<s.hits<<" misses="<<s.misses<<" file_bytes="<<s.file_bytes<<" resident="<<s.resident_bytes<<" peak_resident="<<s.peak_resident_bytes<<" evictions="<<s.evictions<<'\n';
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

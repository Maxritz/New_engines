#include "engine/llama_model.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using Bytes=std::vector<std::uint8_t>;
static void put(Bytes& b,std::uint64_t v,int n) { for(int i=0;i<n;++i) b.push_back(std::uint8_t(v>>(i*8))); }
static void str(Bytes& b,const std::string& s) { put(b,s.size(),8); b.insert(b.end(),s.begin(),s.end()); }
static void u32meta(Bytes& b,const std::string& s,std::uint32_t v) { str(b,s);put(b,4,4);put(b,v,4); }
static void f32meta(Bytes& b,const std::string& s,float v) { str(b,s);put(b,6,4); std::uint32_t x; std::memcpy(&x,&v,4);put(b,x,4); }
struct T { std::string name; std::vector<std::uint64_t> dims; Bytes values; std::size_t offset; };
static void check(bool v) { if(!v) throw std::runtime_error("llama model test failed"); }
static void make_model(const std::string& path,std::uint32_t context=8) {
    std::vector<T> tensors;
    auto add=[&](std::string name,std::vector<std::uint64_t> dims,bool norm=false) {
        T t{std::move(name),std::move(dims),{},0}; std::size_t n=1;for(auto d:t.dims)n*=d;
        for(std::size_t i=0;i<n;++i) { float v=norm?1.f:float(int((i*17+tensors.size()*7)%23)-11)/35.f; std::uint32_t bits; std::memcpy(&bits,&v,4);put(t.values,bits,4); }
        tensors.push_back(std::move(t));
    };
    add("token_embd.weight",{4,8}); add("output_norm.weight",{4},true);
    for(int i=0;i<2;++i) { auto p="blk."+std::to_string(i)+".";
        add(p+"attn_norm.weight",{4},true); add(p+"ffn_norm.weight",{4},true);
        add(p+"attn_q.weight",{4,4}); add(p+"attn_k.weight",{4,2}); add(p+"attn_v.weight",{4,2});
        add(p+"attn_output.weight",{4,4}); add(p+"ffn_gate.weight",{4,8}); add(p+"ffn_up.weight",{4,8}); add(p+"ffn_down.weight",{8,4});
    }
    Bytes b{'G','G','U','F'};put(b,3,4);put(b,tensors.size(),8);put(b,10,8);
    str(b,"general.architecture");put(b,8,4);str(b,"llama");
    u32meta(b,"llama.embedding_length",4);u32meta(b,"llama.feed_forward_length",8);u32meta(b,"llama.attention.head_count",2);
    u32meta(b,"llama.attention.head_count_kv",1);u32meta(b,"llama.block_count",2);u32meta(b,"llama.context_length",context);
    u32meta(b,"llama.rope.dimension_count",2);f32meta(b,"llama.attention.layer_norm_rms_epsilon",1e-5f);f32meta(b,"llama.rope.freq_base",10000.f);
    std::size_t offset=0;
    for(auto& t:tensors) { t.offset=offset; str(b,t.name);put(b,t.dims.size(),4);for(auto d:t.dims)put(b,d,8);put(b,0,4);put(b,offset,8);offset=(offset+t.values.size()+31)/32*32; }
    while(b.size()%32)b.push_back(0);auto start=b.size();
    for(const auto& t:tensors) { b.resize(start+t.offset); b.insert(b.end(),t.values.begin(),t.values.end()); }
    std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),b.size());check(bool(f));
}
int main() {
    const std::string path="llama_model_fixture.tmp";
    try {
        make_model(path); engine::cpu::LlamaModel m(path,4,1024*1024); check(m.vocab_size()==8 && m.position()==0);
        check(!m.set_packed_q8_head(true));check(m.packed_q8_head_bytes()==0);check(m.set_packed_q8_head(false));
        check(m.activation_policy()==engine::cpu::ActivationPolicy::FP32);
        m.set_q8_activations(true);check(m.activation_policy()==engine::cpu::ActivationPolicy::ExperimentalQ8);
        m.set_ggml_q8_activations(true);check(m.activation_policy()==engine::cpu::ActivationPolicy::ExperimentalGgmlQ8);
        m.set_ggml_q8_activations(false);check(m.activation_policy()==engine::cpu::ActivationPolicy::FP32);
        check(m.threads()==1);m.set_threads(2);check(m.threads()==2);m.set_threads(1);
        bool invalid_threads=false;try{m.set_threads(0);}catch(const std::invalid_argument&){invalid_threads=true;}check(invalid_threads && m.threads()==1);
        struct ObserveState { int calls=0; bool should_throw=false; const char* throw_stage=nullptr; } state;
        auto observer=[](void* arg,const char* name,std::size_t,const float* data,std::size_t n){
            auto& st=*static_cast<ObserveState*>(arg);check(name && data && n);++st.calls;if(st.should_throw && (!st.throw_stage || std::string(name)==st.throw_stage))throw std::runtime_error("observer fault");
        };
        m.set_tensor_observer(observer,&state);
        auto observed=m.prefill({1,2,3});check(state.calls==26 && observed.size()==8);
        m.reset();state.calls=0;state.should_throw=true;bool observer_failed=false;
        try{(void)m.prefill({1,2});}catch(const std::runtime_error&){observer_failed=true;}
        check(observer_failed && m.position()==0);
        state.throw_stage="ffn_norm";observer_failed=false;try{(void)m.decode(1);}catch(const std::runtime_error&){observer_failed=true;}
        check(observer_failed && m.position()==0);state.should_throw=false;state.throw_stage=nullptr;
        (void)m.decode(1);check(m.position()==1);m.reset();m.set_tensor_observer(nullptr);
        engine::cpu::Trace trace; m.set_trace(&trace);
        auto first=m.prefill({1,2,3}); check(first.size()==8 && m.position()==3);
        check(trace.entries[static_cast<std::size_t>(engine::cpu::TraceOp::Query)].calls==2);
        check(trace.entries[static_cast<std::size_t>(engine::cpu::TraceOp::Head)].calls==1);
        m.set_trace(nullptr); auto saved=trace.entries[static_cast<std::size_t>(engine::cpu::TraceOp::Query)].calls;
        for(auto v:first) check(std::isfinite(v));
        for(std::size_t i=0;i<first.size();++i)check(first[i]==observed[i]);
        std::vector<float> batchk[2],batchv[2];for(int layer=0;layer<2;++layer)m.copy_kv_cache(layer,batchk[layer],batchv[layer]);
        bool kvbad=false;try{m.copy_kv_cache(2,batchk[0],batchv[0]);}catch(const std::out_of_range&){kvbad=true;}check(kvbad);
        kvbad=false;try{m.copy_kv_cache(0,batchk[0],batchk[0]);}catch(const std::invalid_argument&){kvbad=true;}check(kvbad);
        m.reset(); (void)m.decode(1); (void)m.decode(2); auto second=m.decode(3);
        for(int layer=0;layer<2;++layer){std::vector<float> keys,values;m.copy_kv_cache(layer,keys,values);check(keys.size()==batchk[layer].size() && values.size()==batchv[layer].size());for(std::size_t i=0;i<keys.size();++i)check(std::abs(keys[i]-batchk[layer][i])<1e-6f && std::abs(values[i]-batchv[layer][i])<1e-6f);}
        for(std::size_t i=0;i<first.size();++i) check(std::abs(first[i]-second[i])<1e-7);
        check(trace.entries[static_cast<std::size_t>(engine::cpu::TraceOp::Query)].calls==saved);
        m.set_prefill_attention(engine::cpu::PrefillAttention::TiledOnline);
        m.reset(); (void)m.decode(1); auto mixed=m.prefill({2,3});
        for(std::size_t i=0;i<second.size();++i) check(std::abs(mixed[i]-second[i])<1e-7);
        auto mixed_next=m.decode(4); m.reset(); (void)m.prefill({1,2,3}); auto full_next=m.decode(4);
        for(std::size_t i=0;i<mixed_next.size();++i) check(std::abs(mixed_next[i]-full_next[i])<1e-7);
        m.reset(); (void)m.decode(1); (void)m.decode(2); (void)m.decode(3);
        bool bad=false;try{m.set_prefill_attention(static_cast<engine::cpu::PrefillAttention>(42));}catch(const std::invalid_argument&){bad=true;}check(bad);
        m.reset();check(m.prefill({1,2},false).empty() && m.position()==2);auto chunk=m.prefill({3});m.reset();auto whole=m.prefill({1,2,3});
        check(chunk.size()==whole.size());for(std::size_t i=0;i<chunk.size();++i)check(std::abs(chunk[i]-whole[i])<1e-4);
        m.reset();check(m.prefill({1},false).empty() && m.position()==1);m.prefill({2,3},false);check(m.position()==3);
        bad=false;try{(void)m.prefill({8});}catch(const std::out_of_range&){bad=true;}check(bad && m.position()==3);
        (void)m.decode(4);bad=false;try{(void)m.decode(1);}catch(const std::out_of_range&){bad=true;}check(bad && m.position()==4);
        bad=false;try{engine::cpu::LlamaModel limited(path,4,1);}catch(const std::runtime_error&){bad=true;}check(bad);
        bad=false;try{engine::cpu::LlamaModel longctx(path,9,1024*1024);}catch(const std::runtime_error&){bad=true;}check(bad);
        // Synthetic long-context boundary test; this is not a trained 4096
        // model or an external llama.cpp quality/performance comparison.
        make_model(path,4128);engine::cpu::LlamaModel long_model(path,4128,1024*1024);
        std::vector<std::int32_t> long_ids(4096);for(std::size_t i=0;i<long_ids.size();++i)long_ids[i]=std::int32_t(i%8);
        auto last=long_model.prefill(long_ids);check(long_model.position()==4096);for(auto x:last)check(std::isfinite(x));
        std::vector<float> longk,longv;long_model.copy_kv_cache(0,longk,longv);check(longk.size()==4096*2 && longv.size()==4096*2);
        auto after=long_model.decode(2);check(long_model.position()==4097);for(auto x:after)check(std::isfinite(x));
        long_model.reset();long_model.prefill(std::vector<std::int32_t>(long_ids.begin(),long_ids.end()-1),false);auto chunked=long_model.prefill({long_ids.back()});
        for(std::size_t i=0;i<last.size();++i)check(std::isfinite(chunked[i]) && std::abs(last[i]-chunked[i])<1e-5f);
        auto after_chunked=long_model.decode(2);for(std::size_t i=0;i<after.size();++i)check(std::abs(after[i]-after_chunked[i])<1e-5f);
        engine::cpu::LlamaModel context4096(path,4096,1024*1024);std::vector<std::int32_t> short_ids(long_ids.begin(),long_ids.begin()+32);(void)context4096.prefill(short_ids);for(int i=0;i<16;++i)(void)context4096.decode(i%8);check(context4096.position()==48);
        std::remove(path.c_str()); std::cout<<"dense Llama model tests passed\n";return 0;
    } catch(const std::exception& e) {std::remove(path.c_str());std::cerr<<e.what()<<'\n';return 1;}
}

#include "engine/llama_model.h"
#include "engine/microbatch.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <limits>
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
static void make_model(const std::string& path,std::uint32_t context=8,bool moe=false,std::uint32_t used=2,std::uint32_t experts=2) {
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
        add(p+"attn_output.weight",{4,4});
        if(moe){add(p+"ffn_gate_inp.weight",{4,experts});add(p+"ffn_gate_exps.weight",{4,8,experts});add(p+"ffn_up_exps.weight",{4,8,experts});add(p+"ffn_down_exps.weight",{8,4,experts});}
        else {add(p+"ffn_gate.weight",{4,8}); add(p+"ffn_up.weight",{4,8}); add(p+"ffn_down.weight",{8,4});}
    }
    Bytes b{'G','G','U','F'};put(b,3,4);put(b,tensors.size(),8);put(b,moe?12:10,8);
    str(b,"general.architecture");put(b,8,4);str(b,"llama");
    u32meta(b,"llama.embedding_length",4);u32meta(b,"llama.feed_forward_length",8);u32meta(b,"llama.attention.head_count",2);
    u32meta(b,"llama.attention.head_count_kv",1);u32meta(b,"llama.block_count",2);u32meta(b,"llama.context_length",context);
    u32meta(b,"llama.rope.dimension_count",2);f32meta(b,"llama.attention.layer_norm_rms_epsilon",1e-5f);f32meta(b,"llama.rope.freq_base",10000.f);
    if(moe){u32meta(b,"llama.expert_count",experts);u32meta(b,"llama.expert_used_count",used);}
    std::size_t offset=0;
    for(auto& t:tensors) { t.offset=offset; str(b,t.name);put(b,t.dims.size(),4);for(auto d:t.dims)put(b,d,8);put(b,0,4);put(b,offset,8);offset=(offset+t.values.size()+31)/32*32; }
    while(b.size()%32)b.push_back(0);auto start=b.size();
    for(const auto& t:tensors) { b.resize(start+t.offset); b.insert(b.end(),t.values.begin(),t.values.end()); }
    std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),b.size());check(bool(f));
}
static void continuous_test(const std::string& path) {
    using engine::cpu::LlamaModel;using engine::cpu::SequenceToken;
    LlamaModel batch(path,8,1024*1024);batch.set_threads(2);std::vector<std::unique_ptr<LlamaModel>> refs;
    for(std::uint64_t id=0;id<10;++id){batch.create_sequence(id);refs.emplace_back(std::make_unique<LlamaModel>(path,8,1024*1024));}
    {std::vector<float> keys{9},values{9};batch.copy_sequence_kv(0,0,keys,values);check(keys.empty() && values.empty());
     keys.push_back(9);values.push_back(9);batch.copy_kv_cache(0,keys,values);check(keys.empty() && values.empty());}
    auto compare=[&](const std::vector<SequenceToken>& in){
        auto out=batch.decode_sequences(in);check(out.size()==in.size());
        for(std::size_t j=0;j<in.size();++j){auto id=in[j].sequence_id;auto expected=refs[id]->decode(in[j].token);
            check(batch.sequence_position(id)==refs[id]->position());check(expected.size()==out[j].size());
            for(std::size_t k=0;k<expected.size();++k)check(std::isfinite(out[j][k]) && std::abs(out[j][k]-expected[k])<1e-5f);
            for(std::size_t layer=0;layer<2;++layer){std::vector<float> ak,av,bk,bv;batch.copy_sequence_kv(id,layer,ak,av);refs[id]->copy_kv_cache(layer,bk,bv);check(ak.size()==bk.size());for(std::size_t i=0;i<ak.size();++i)check(std::abs(ak[i]-bk[i])<1e-5f && std::abs(av[i]-bv[i])<1e-5f);}
        }
    };
    // A mixed-length population, >8-token GEMM tiles, reordering and joining.
    compare({{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,1},{8,2}});
    compare({{8,3},{2,1},{1,7},{0,6}});
    compare({{9,4},{0,5},{3,2},{8,6},{5,1},{2,7},{1,3},{7,6}});
    auto before=batch.sequence_position(0);bool bad=false;
    try{batch.decode_sequences({{0,1},{0,2}});}catch(const std::invalid_argument&){bad=true;}check(bad && batch.sequence_position(0)==before);
    bad=false;try{batch.decode_sequences({{0,1},{1000,2}});}catch(const std::out_of_range&){bad=true;}check(bad && batch.sequence_position(0)==before);
    bad=false;try{batch.decode_sequences({{0,1},{1,8}});}catch(const std::out_of_range&){bad=true;}check(bad && batch.sequence_position(0)==before);
    bad=false;try{batch.decode_sequences({});}catch(const std::invalid_argument&){bad=true;}check(bad);
    bad=false;try{batch.create_sequence(0);}catch(const std::invalid_argument&){bad=true;}check(bad);
    bad=false;try{batch.set_q8_activations(true);}catch(const std::logic_error&){bad=true;}check(bad);
    struct State{bool fail=true;} state;
    auto observer=[](void* p,const char* name,std::size_t,const float*,std::size_t){if(static_cast<State*>(p)->fail && std::string(name)=="result_output")throw std::runtime_error("injected");};
    batch.set_tensor_observer(observer,&state);std::vector<float> ak,av,bk,bv;batch.copy_sequence_kv(0,1,ak,av);
    bad=false;try{batch.decode_sequences({{0,2},{4,1}});}catch(const std::runtime_error&){bad=true;}check(bad && batch.sequence_position(0)==before && batch.sequence_position(4)==1);
    batch.copy_sequence_kv(0,1,bk,bv);check(ak==bk && av==bv);batch.set_tensor_observer(nullptr);
    compare({{0,2},{4,1}});
    batch.remove_sequence(2);bad=false;try{batch.sequence_position(2);}catch(const std::out_of_range&){bad=true;}check(bad);
    batch.create_sequence(2);refs[2]->reset();compare({{2,7},{1,6}});
    batch.reset_sequence(0);refs[0]->reset();check(batch.sequence_position(0)==0);compare({{0,3},{2,2}});
    // The legacy default sequence is distinct from every continuous sequence.
    auto default_out=batch.decode(4);LlamaModel standalone(path,8,1024*1024);auto exp=standalone.decode(4);
    for(std::size_t i=0;i<exp.size();++i)check(std::abs(exp[i]-default_out[i])<1e-6f);
    check(batch.sequence_position(0)==1);batch.reset();check(batch.position()==0 && batch.sequence_position(0)==1);
    while(batch.sequence_position(9)<8)compare({{9,1}});
    bad=false;try{batch.decode_sequences({{0,1},{9,1}});}catch(const std::out_of_range&){bad=true;}check(bad && batch.sequence_position(0)==1);
}
static void parallel_trace_test(const std::string& path) {
    using namespace engine::cpu;
    LlamaModel traced(path,8,1024*1024),plain(path,8,1024*1024);traced.set_threads(2);plain.set_threads(2);
    for(int i=0;i<4;++i){traced.create_sequence(i);plain.create_sequence(i);}
    Trace trace;traced.set_trace(&trace);
    for(int t=0;t<3;++t){std::vector<SequenceToken> input;for(int i=0;i<4;++i)input.push_back({std::uint64_t(i),std::int32_t((t+i)%7+1)});auto a=traced.decode_sequences(input),b=plain.decode_sequences(input);check(a==b);}
    check(trace.entries[static_cast<std::size_t>(TraceOp::FfnFused)].calls==6);
    check(trace.entries[static_cast<std::size_t>(TraceOp::Gate)].calls==0);
    traced.set_trace(nullptr);
}
static void q8_parallel_schedule_test(const std::string& path) {
    using namespace engine::cpu;
    // The synthetic fixture has F32 weights, exercising unsupported-format
    // fallback even when approximate activation policies are selected.
    for(int mode=0;mode<2;++mode){
        LlamaModel parallel(path,8,1024*1024),serial(path,8,1024*1024);
        parallel.set_threads(2);serial.set_threads(1);
        if(mode){parallel.set_ggml_q8_activations(true);serial.set_ggml_q8_activations(true);}
        else {parallel.set_q8_activations(true);serial.set_q8_activations(true);}
        for(int i=0;i<4;++i){parallel.create_sequence(i);serial.create_sequence(i);}
        Trace trace;parallel.set_trace(&trace);
        for(int t=0;t<3;++t){std::vector<SequenceToken> req;for(int i=0;i<4;++i)req.push_back({std::uint64_t(i),std::int32_t((t+i)%7+1)});check(parallel.decode_sequences(req)==serial.decode_sequences(req));}
        check(trace.entries[static_cast<std::size_t>(TraceOp::FfnFused)].calls==6);
    }
}
static void nonfinite_logits_test(const std::string& path) {
    using namespace engine::cpu;
    LlamaModel model(path,8,1024*1024);model.set_threads(2);
    for(int i=0;i<4;++i)model.create_sequence(i);
    // Fault injection at the observed logits boundary. The borrowed buffer is
    // actually mutable scratch, even though ordinary observers must treat it as const.
    auto poison=[](void* user,const char* name,std::size_t,const float* x,std::size_t n){
        if(std::string(name)=="result_output")const_cast<float*>(x)[n-1]=*static_cast<float*>(user);
    };
    for(float value:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}) {
        model.set_tensor_observer(poison,&value);bool bad=false;
        try{model.decode_sequences({{0,1},{1,2},{2,3},{3,4}});}catch(const std::runtime_error&){bad=true;}
        check(bad);for(int i=0;i<4;++i)check(model.sequence_position(i)==0);
    }
    model.set_tensor_observer(nullptr);check(model.decode_sequences({{0,1},{1,2},{2,3},{3,4}}).size()==4);
}
static void scheduler_test(const std::string& path) {
    using namespace engine::cpu;
    LlamaModel model(path,8,1024*1024),reference(path,8,1024*1024);
    for(int i=0;i<5;++i){model.create_sequence(i);reference.create_sequence(i);}
    MicrobatchScheduler q(model,5,2);check(q.flush().requests.empty());
    for(int i=0;i<5;++i)q.enqueue({std::uint64_t(i),std::int32_t(i+1)});
    bool bad=false;try{q.enqueue({0,1});}catch(const std::length_error&){bad=true;}check(bad);
    for(int offset=0;offset<5;offset+=2){auto r=q.flush();auto expected=reference.decode_sequences(r.requests);check(r.requests.size()==std::size_t(std::min(2,5-offset)));
        for(std::size_t j=0;j<r.requests.size();++j){check(r.requests[j].sequence_id==std::size_t(offset)+j);for(std::size_t k=0;k<r.logits[j].size();++k)check(std::abs(r.logits[j][k]-expected[j][k])<1e-6f);}}
    q.enqueue({0,1});bad=false;try{q.enqueue({0,2});}catch(const std::invalid_argument&){bad=true;}check(bad && q.pending()==1);
    check(q.cancel(0) && !q.cancel(0));bad=false;try{q.enqueue({99,1});}catch(const std::out_of_range&){bad=true;}check(bad && !q.pending());
    q.enqueue({0,1});q.enqueue({1,1});
    auto fail=[](void*,const char* name,std::size_t,const float*,std::size_t){if(std::string(name)=="result_output")throw std::runtime_error("injected");};
    model.set_tensor_observer(fail);bad=false;try{q.flush();}catch(const std::runtime_error&){bad=true;}check(bad && q.pending()==2 && model.sequence_position(0)==1 && model.sequence_position(1)==1);
    model.set_tensor_observer(nullptr);auto done=q.flush();check(done.requests.size()==2 && q.pending()==0 && model.sequence_position(0)==2);
}
int main() {
    const std::string path="llama_model_fixture.tmp";
    try {
        make_model(path); scheduler_test(path); parallel_trace_test(path); q8_parallel_schedule_test(path); nonfinite_logits_test(path); engine::cpu::LlamaModel m(path,4,1024*1024); check(m.vocab_size()==8 && m.position()==0);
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
        continuous_test(path);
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
        // Tiny synthetic two-expert fixture: batch/decode equivalence, reset,
        // observer exceptions and top-k fixtures and explicit rejection of invalid counts.
        make_model(path,8,true);continuous_test(path);engine::cpu::LlamaModel mm(path,8,1024*1024);
        auto mb=mm.prefill({1,2,3});std::vector<float> mk,mv;mm.copy_kv_cache(0,mk,mv);
        mm.reset();(void)mm.decode(1);(void)mm.decode(2);auto ms=mm.decode(3);
        for(std::size_t i=0;i<mb.size();++i)check(std::abs(mb[i]-ms[i])<1e-6f);
        std::vector<float> sk,sv;mm.copy_kv_cache(0,sk,sv);check(sk.size()==mk.size());for(std::size_t i=0;i<sk.size();++i)check(std::abs(sk[i]-mk[i])<1e-6f && std::abs(sv[i]-mv[i])<1e-6f);
        mm.reset();state.should_throw=true;state.throw_stage="ffn_moe_out";mm.set_tensor_observer(observer,&state);observer_failed=false;try{mm.prefill({1,2});}catch(const std::runtime_error&){observer_failed=true;}check(observer_failed && mm.position()==0);mm.copy_kv_cache(0,sk,sv);check(sk.empty() && sv.empty());
        make_model(path,8,true,1);continuous_test(path);
        make_model(path,8,true,2,3);continuous_test(path);
        make_model(path,8,true,0);bad=false;try{engine::cpu::LlamaModel unsupported(path,8,1024*1024);}catch(const std::runtime_error&){bad=true;}check(bad);
        std::remove(path.c_str()); std::cout<<"Llama and restricted MoE model tests passed\n";return 0;
    } catch(const std::exception& e) {std::remove(path.c_str());std::cerr<<e.what()<<'\n';return 1;}
}

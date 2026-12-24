#include "engine/llama_model.h"
#include "engine/prompt_lookup.h"
#include "engine/gguf.h"
#include "engine/microbatch.h"
#include "engine/speculative.h"
#include "engine/sampling_primitives.h"
#include "engine/parallel_speculative.h"
#include <algorithm>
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
struct T { std::string name; std::vector<std::uint64_t> dims; Bytes values; std::size_t offset; std::uint32_t type=0; };
static void check(bool v) { if(!v) throw std::runtime_error("llama model test failed"); }
static void make_model(const std::string& path,std::uint32_t context=8,bool moe=false,std::uint32_t used=2,std::uint32_t experts=2,bool qwen=false,std::uint32_t vocab=8,bool reference_fixture=false,bool prism=false,bool quantized_moe=false,bool split_fixture=false) {
    const std::uint32_t width=quantized_moe?32:4, hidden=quantized_moe?(split_fixture?64:32):8;
    std::vector<T> tensors;
    auto add=[&](std::string name,std::vector<std::uint64_t> dims,bool norm=false) {
        T t{std::move(name),std::move(dims),{},0}; std::size_t n=1;for(auto d:t.dims)n*=d;
        if(quantized_moe && t.dims.size()==3){check(n%32==0);t.type=8;for(std::size_t b=0;b<n/32;++b){put(t.values,0x2000,2);for(std::size_t j=0;j<32;++j)put(t.values,std::uint8_t(int((b*11+j*7+tensors.size()*3)%23)-11),1);}}
        else for(std::size_t i=0;i<n;++i) { float v=norm?1.f:float(int((i*17+tensors.size()*7)%23)-11)/35.f; std::uint32_t bits; std::memcpy(&bits,&v,4);put(t.values,bits,4); }
        tensors.push_back(std::move(t));
    };
    add("token_embd.weight",{width,vocab}); add("output_norm.weight",{width},true);
    for(int i=0;i<2;++i) { auto p="blk."+std::to_string(i)+".";
        add(p+"attn_norm.weight",{width},true); add(p+"ffn_norm.weight",{width},true);
        add(p+"attn_q.weight",{width,qwen?2*width:width}); add(p+"attn_k.weight",{width,qwen?width:width/2}); add(p+"attn_v.weight",{width,qwen?width:width/2});
        add(p+"attn_output.weight",{qwen?2*width:width,width});
        if(qwen){add(p+"attn_q_norm.weight",{width},true);add(p+"attn_k_norm.weight",{width},true);}
        if(moe){add(p+"ffn_gate_inp.weight",{width,experts});add(p+"ffn_gate_exps.weight",{width,hidden,experts});add(p+"ffn_up_exps.weight",{width,hidden,experts});add(p+"ffn_down_exps.weight",{hidden,width,experts});}
        else {add(p+"ffn_gate.weight",{width,hidden}); add(p+"ffn_up.weight",{width,hidden}); add(p+"ffn_down.weight",{hidden,width});}
    }
    Bytes b{'G','G','U','F'};put(b,3,4);put(b,tensors.size(),8);put(b,(qwen?15:moe?12:10)+(reference_fixture?4:0)+(prism?1:0),8);
    const std::string arch=qwen?"qwen3moe":"llama", a=arch+".";
    str(b,"general.architecture");put(b,8,4);str(b,arch);
    if(prism)u32meta(b,"prism.hadamard.version",2);
    if(reference_fixture){
        str(b,"tokenizer.ggml.model");put(b,8,4);str(b,"llama");
        str(b,"tokenizer.ggml.tokens");put(b,9,4);put(b,8,4);put(b,vocab,8);
        for(std::size_t i=0;i<vocab;++i)str(b,i==0?"<unk>":i==1?"<s>":i==2?"</s>":"token"+std::to_string(i));
        str(b,"tokenizer.ggml.scores");put(b,9,4);put(b,6,4);put(b,vocab,8);for(std::size_t i=0;i<vocab;++i)put(b,0,4);
        str(b,"tokenizer.ggml.token_type");put(b,9,4);put(b,5,4);put(b,vocab,8);for(std::size_t i=0;i<vocab;++i)put(b,i==0?2:i<3?3:1,4);
    }
    u32meta(b,a+"embedding_length",width);u32meta(b,a+"feed_forward_length",hidden);u32meta(b,a+"attention.head_count",2);
    u32meta(b,a+"attention.head_count_kv",1);u32meta(b,a+"block_count",2);u32meta(b,a+"context_length",context);
    u32meta(b,a+"rope.dimension_count",qwen?width:width/2);f32meta(b,a+"attention.layer_norm_rms_epsilon",1e-5f);f32meta(b,a+"rope.freq_base",10000.f);
    if(moe){u32meta(b,a+"expert_count",experts);u32meta(b,a+"expert_used_count",used);}
    if(qwen){u32meta(b,a+"attention.key_length",4);u32meta(b,a+"attention.value_length",4);u32meta(b,a+"expert_feed_forward_length",8);}
    std::size_t offset=0;
    for(auto& t:tensors) { t.offset=offset; str(b,t.name);put(b,t.dims.size(),4);for(auto d:t.dims)put(b,d,8);put(b,t.type,4);put(b,offset,8);offset=(offset+t.values.size()+31)/32*32; }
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
    // Roll back a suffix and replay it alongside an unaffected sequence.
    // Recreate the reference prefix, exercising all layers and both dense/MoE fixtures.
    auto unaffected=batch.sequence_position(1);
    std::vector<float> pre_k,pre_v,post_k,post_v;
    batch.copy_sequence_kv(1,0,pre_k,pre_v);
    batch.rewind_sequence(0,1);refs[0]->reset();refs[0]->decode(1);
    check(batch.sequence_position(0)==1 && batch.sequence_position(1)==unaffected);
    batch.copy_sequence_kv(1,0,post_k,post_v);check(pre_k==post_k && pre_v==post_v);
    compare({{0,6},{1,2}});
    auto p=batch.sequence_position(0);
    bool rewind_bad=false;try{batch.rewind_sequence(0,p+1);}catch(const std::out_of_range&){rewind_bad=true;}
    check(rewind_bad && batch.sequence_position(0)==p);
    rewind_bad=false;try{batch.rewind_sequence(999,0);}catch(const std::out_of_range&){rewind_bad=true;}
    check(rewind_bad && batch.sequence_position(0)==p);
    batch.rewind_sequence(0,p);check(batch.sequence_position(0)==p);
    batch.rewind_sequence(0,0);refs[0]->reset();check(batch.sequence_position(0)==0);
    compare({{0,1},{2,2}});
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
static void speculative_test(const std::string& path) {
    using namespace engine::cpu;
    LlamaModel m(path,8,1024*1024), ref(path,8,1024*1024);
    for(int i=0;i<3;++i){m.create_sequence(i);ref.create_sequence(i);}
    auto seed=m.decode_sequences({{0,1},{1,2},{2,3}});
    auto seed_ref=ref.decode_sequences({{0,1},{1,2},{2,3}});check(seed==seed_ref);
    auto argmax=[](const std::vector<float>& x){return std::int32_t(std::max_element(x.begin(),x.end())-x.begin());};
    // Generate an oracle continuation, then make one rejection, one complete
    // acceptance, and one empty proposal with identical prefix semantics.
    std::vector<std::int32_t> candidates;auto cur=seed_ref[0];
    for(int j=0;j<3;++j){auto tok=argmax(cur);candidates.push_back(tok);cur=ref.decode_sequences({{0,tok}})[0];}
    auto mismatch=std::int32_t((argmax(seed[1])+1)%m.vocab_size());
    std::vector<GreedyDraft> drafts={{0,candidates,seed[0]},{1,{mismatch},seed[1]},{2,{},seed[2]}};
    auto result=verify_greedy_drafts(m,drafts);
    check(result.size()==3 && result[0].accepted==3 && result[0].next_logits==cur && result[0].next_token==argmax(cur));
    check(result[1].accepted==0 && result[1].next_logits==seed[1] && result[1].next_token==argmax(seed[1]));
    check(result[2].accepted==0 && result[2].next_logits==seed[2]);
    check(m.sequence_position(0)==4 && m.sequence_position(1)==1 && m.sequence_position(2)==1);
    for(std::size_t layer=0;layer<2;++layer){std::vector<float> ak,av,bk,bv;m.copy_sequence_kv(0,layer,ak,av);ref.copy_sequence_kv(0,layer,bk,bv);check(ak==bk && av==bv);}
    bool bad=false;try{verify_greedy_drafts(m,{{1,{},seed[1]},{1,{},seed[1]}});}catch(const std::invalid_argument&){bad=true;}check(bad && m.sequence_position(1)==1);
    bad=false;try{verify_greedy_drafts(m,{{1,{-1},seed[1]}});}catch(const std::out_of_range&){bad=true;}check(bad && m.sequence_position(1)==1);
    auto nan=seed[1];nan[0]=std::numeric_limits<float>::quiet_NaN();
    bad=false;try{verify_greedy_drafts(m,{{1,{},nan}});}catch(const std::invalid_argument&){bad=true;}check(bad);
    auto equal=std::vector<float>(m.vocab_size(),0);auto tied=verify_greedy_drafts(m,{{1,{},equal}});check(tied[0].next_token==0);
    // Both sequences accept on the first batch; the second stops on a later
    // mismatch while the first continues, exercising changing batch sizes.
    auto a1=argmax(seed[1]),a2=argmax(seed[2]);
    auto expected1=ref.decode_sequences({{1,a1},{2,a2}});
    auto wrong2=std::int32_t((argmax(expected1[1])+1)%m.vocab_size());
    auto b1=argmax(expected1[0]);
    auto expected2=ref.decode_sequences({{1,b1}})[0];
    auto mixed=verify_greedy_drafts(m,{{1,{a1,b1},seed[1]},{2,{a2,wrong2},seed[2]}});
    check(mixed[0].accepted==2 && mixed[1].accepted==1);
    for(std::size_t k=0;k<expected2.size();++k)check(std::abs(mixed[0].next_logits[k]-expected2[k])<1e-5f);
    for(std::size_t k=0;k<expected1[1].size();++k)check(std::abs(mixed[1].next_logits[k]-expected1[1][k])<1e-5f);
    check(m.sequence_position(1)==3 && m.sequence_position(2)==2);
    // Force a failure on the second committed decode. All earlier accepted KV
    // must roll back, including across the different candidate sequences.
    struct Failure {int calls=0;} failure;
    auto observer=[](void* p,const char* name,std::size_t,const float*,std::size_t){if(std::string(name)=="result_output" && ++static_cast<Failure*>(p)->calls==2)throw std::runtime_error("injected failure");};
    auto first=argmax(cur);auto following=ref.decode_sequences({{0,first}})[0];auto second=argmax(following);
    m.set_tensor_observer(observer,&failure);
    auto start=m.sequence_position(0);std::vector<float> ak,av,bk,bv;m.copy_sequence_kv(0,0,ak,av);
    bad=false;try{verify_greedy_drafts(m,{{0,{first,second},cur}});}catch(const std::runtime_error&){bad=true;}
    m.set_tensor_observer(nullptr);
    check(bad && failure.calls==2 && m.sequence_position(0)==start);
    m.copy_sequence_kv(0,0,bk,bv);check(ak==bk && av==bv);
    // Empty and invalid input must never advance a sequence.
    bad=false;try{verify_greedy_drafts(m,{});}catch(const std::invalid_argument&){bad=true;}check(bad);
}
static void prompt_lookup_model_test(const std::string& path) {
    using namespace engine::cpu;
    const std::vector<std::int32_t> prompt{1,2,1,2,1,2};
    auto check_close=[](const std::vector<float>& a,const std::vector<float>& b,float tolerance){check(a.size()==b.size());for(std::size_t i=0;i<a.size();++i)check(std::abs(a[i]-b[i])<=tolerance);};
    for(bool batch:{false,true})for(bool adaptive:{false,true}){
        LlamaModel m(path,32,1024*1024),ref(path,32,1024*1024);m.set_threads(2);ref.set_threads(2);
        auto history=prompt;auto logits=m.prefill(prompt),reference=ref.prefill(prompt);PromptLookupOptions opt;opt.batched_verify=batch;opt.max_draft=4;
        PromptLookupGovernor governor(4);auto result=prompt_lookup_generate(m,history,logits,8,{},opt,adaptive?&governor:nullptr);
        std::vector<std::int32_t> want;for(int i=0;i<8;++i){auto token=std::int32_t(std::max_element(reference.begin(),reference.end())-reference.begin());want.push_back(token);reference=ref.decode(token);}
        check(result.tokens==want && history.size()==prompt.size()+want.size() && m.position()==history.size());
        check(std::equal(want.begin(),want.end(),history.begin()+prompt.size()));check(result.accepted<=result.proposed && result.steps>0);
        if(!adaptive)check(result.proposed>0);
        check_close(logits,reference,batch?1e-5f:0.f);
        for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;m.copy_kv_cache(l,k,v);ref.copy_kv_cache(l,rk,rv);check_close(k,rk,batch?1e-5f:0.f);check_close(v,rv,batch?1e-5f:0.f);}
        if(adaptive){std::uint64_t samples=0;for(int d=0;d<=4;++d)samples+=governor.observations(d);check(samples==result.steps);}
    }
    // Stop commits exactly one token and no further KV.
    {LlamaModel m(path,32,1024*1024);auto history=prompt;auto logits=m.prefill(prompt);const auto first=std::int32_t(std::max_element(logits.begin(),logits.end())-logits.begin());
     auto out=prompt_lookup_generate(m,history,logits,8,{first});check(out.stopped && out.tokens==std::vector<std::int32_t>{first} && m.position()==prompt.size()+1);}
    // Exceptions rewind all committed KV and do not mutate caller-owned state.
    for(bool batch:{false,true}){
     LlamaModel m(path,32,1024*1024);auto history=prompt;auto logits=m.prefill(prompt);auto old_history=history;auto old_logits=logits;std::vector<float> k,v,k2,v2;m.copy_kv_cache(0,k,v);
     struct Fail{int calls=0;};Fail fail;
     auto observer=[](void* p,const char* name,std::size_t,const float*,std::size_t){if(std::string(name)=="result_output" && ++static_cast<Fail*>(p)->calls==1)throw std::runtime_error("injected lookup failure");};
     m.set_tensor_observer(observer,&fail);PromptLookupOptions opt;opt.batched_verify=batch;opt.max_draft=4;PromptLookupGovernor g(4);bool bad=false;
     try{prompt_lookup_generate(m,history,logits,8,{},opt,&g);}catch(const std::runtime_error&){bad=true;}m.set_tensor_observer(nullptr);
     check(bad && m.position()==prompt.size() && history==old_history && logits==old_logits);m.copy_kv_cache(0,k2,v2);check(k==k2 && v==v2);for(int i=0;i<=4;++i)check(g.observations(i)==0);
    }
    {LlamaModel m(path,32,1024*1024);auto history=prompt;auto logits=m.prefill(prompt);auto copy=history;PromptLookupOptions opt;opt.max_draft=0;
     auto zero=prompt_lookup_generate(m,history,logits,0,{},opt);check(zero.tokens.empty() && history==copy && m.position()==prompt.size());
     bool bad=false;try{prompt_lookup_generate(m,history,logits,27,{},opt);}catch(const std::invalid_argument&){bad=true;}check(bad && history==copy && m.position()==prompt.size());
     history.pop_back();bad=false;try{prompt_lookup_generate(m,history,logits,1,{},opt);}catch(const std::invalid_argument&){bad=true;}check(bad && m.position()==prompt.size());}
}
static void greedy_tree_test(const std::string& path) {
    using namespace engine::cpu;
    auto argmax=[](const std::vector<float>& x){return std::int32_t(std::max_element(x.begin(),x.end())-x.begin());};
    LlamaModel m(path,16,1024*1024),ref(path,16,1024*1024);
    auto seed=m.decode(1), cur=ref.decode(1);auto a=argmax(cur);cur=ref.decode(a);auto b=argmax(cur);cur=ref.decode(b);
    auto wronga=std::int32_t((a+1)%m.vocab_size()),wrongb=std::int32_t((b+1)%m.vocab_size());
    std::vector<GreedyTreeNode> tree{{tree_root,wronga},{tree_root,a},{1,wrongb},{1,b},{0,a}};
    auto out=verify_greedy_tree_serial(m,tree,seed);
    check(out.accepted_nodes==std::vector<std::size_t>({1,3}) && out.next_logits==cur && out.next_token==argmax(cur) && m.position()==3);
    auto empty=verify_greedy_tree_serial(m,{},cur);check(empty.accepted_nodes.empty() && empty.next_logits==cur && empty.next_token==argmax(cur));
    m.rewind(1);bool bad=false;
    try{verify_greedy_tree_serial(m,{{tree_root,a},{tree_root,a}},seed);}catch(const std::invalid_argument&){bad=true;}check(bad && m.position()==1);
    bad=false;try{verify_greedy_tree_serial(m,{{0,a}},seed);}catch(const std::invalid_argument&){bad=true;}check(bad && m.position()==1);
    bad=false;try{verify_greedy_tree_serial(m,{{tree_root,-1}},seed);}catch(const std::out_of_range&){bad=true;}check(bad && m.position()==1);
    struct Failure{int calls=0;} fail;
    auto observer=[](void* p,const char* name,std::size_t,const float*,std::size_t){if(std::string(name)=="result_output" && ++static_cast<Failure*>(p)->calls==2)throw std::runtime_error("tree injected");};
    m.set_tensor_observer(observer,&fail);bad=false;try{verify_greedy_tree_serial(m,tree,seed);}catch(const std::runtime_error&){bad=true;}m.set_tensor_observer(nullptr);
    check(bad && m.position()==1);std::vector<float> k,v,rk,rv;m.copy_kv_cache(0,k,v);ref.rewind(1);ref.copy_kv_cache(0,rk,rv);check(k==rk && v==rv);
}
static void batched_verifier_test(const std::string& path) {
    using namespace engine::cpu;
    auto argmax=[](const std::vector<float>& x){return std::int32_t(std::max_element(x.begin(),x.end())-x.begin());};
    for(int mode=0;mode<2;++mode)for(int mismatch=0;mismatch<=4;++mismatch) {
        LlamaModel m(path,8,1024*1024),oracle(path,8,1024*1024);m.set_threads(2);
        if(mode)m.set_prefill_attention(PrefillAttention::TiledOnline);
        auto prefix=m.decode(1);auto cur=oracle.decode(1);std::vector<std::int32_t> draft;
        for(int i=0;i<4;++i){auto token=argmax(cur);draft.push_back(token);cur=oracle.decode(token);}
        if(mismatch<4)draft[mismatch]=(draft[mismatch]+1)%m.vocab_size();
        LlamaModel ref(path,8,1024*1024);auto want=ref.decode(1);
        for(int i=0;i<mismatch;++i)want=ref.decode(draft[i]);
        auto result=verify_greedy_draft_batched(m,draft,prefix);
        check(result.accepted==std::size_t(mismatch) && result.next_token==argmax(want) && m.position()==1+std::size_t(mismatch));
        for(std::size_t j=0;j<want.size();++j)check(std::abs(result.next_logits[j]-want[j])<1e-5f);
        for(int layer=0;layer<2;++layer){std::vector<float> ak,av,bk,bv;m.copy_kv_cache(layer,ak,av);ref.copy_kv_cache(layer,bk,bv);check(ak.size()==bk.size());for(std::size_t j=0;j<ak.size();++j)check(std::abs(ak[j]-bk[j])<1e-5f && std::abs(av[j]-bv[j])<1e-5f);}
        auto empty=verify_greedy_draft_batched(m,{},result.next_logits);check(empty.accepted==0 && empty.next_logits==result.next_logits);
    }
    LlamaModel m(path,8,1024*1024),ref(path,8,1024*1024);m.set_threads(2);
    auto seed=m.decode(1);ref.decode(1);const std::vector<std::int32_t> ids{2,3,4,5};auto all=m.prefill_all_logits(ids);
    check(all.size()==ids.size()*m.vocab_size());
    for(std::size_t t=0;t<ids.size();++t){auto r=ref.decode(ids[t]);for(std::size_t j=0;j<r.size();++j)check(std::abs(all[t*r.size()+j]-r[j])<1e-5f);}
    m.rewind(1);check(m.position()==1);bool bad=false;
    try{m.rewind(2);}catch(const std::out_of_range&){bad=true;}check(bad && m.position()==1);
    struct Failure{bool enabled=true;} fail;
    auto observer=[](void* p,const char* name,std::size_t,const float*,std::size_t){if(static_cast<Failure*>(p)->enabled && std::string(name)=="result_output")throw std::runtime_error("injected");};
    m.set_tensor_observer(observer,&fail);bad=false;try{verify_greedy_draft_batched(m,ids,seed);}catch(const std::runtime_error&){bad=true;}m.set_tensor_observer(nullptr);check(bad && m.position()==1);
    bad=false;try{verify_greedy_draft_batched(m,{1,2,3,4,5,6,7,1},seed);}catch(const std::invalid_argument&){bad=true;}check(bad && m.position()==1);
    bad=false;try{verify_greedy_draft_batched(m,{-1},seed);}catch(const std::out_of_range&){bad=true;}check(bad && m.position()==1);
    auto nan=seed;nan[0]=std::numeric_limits<float>::quiet_NaN();bad=false;try{verify_greedy_draft_batched(m,{},nan);}catch(const std::invalid_argument&){bad=true;}check(bad);
}
static void sampled_and_multisequence_test(const std::string& path) {
    using namespace engine::cpu;
    auto argmax=[](const std::vector<float>& x){return std::int32_t(std::max_element(x.begin(),x.end())-x.begin());};
    LlamaModel m(path,8,1024*1024),ref(path,8,1024*1024);m.set_threads(2);
    auto default_seed=m.decode(3);auto default_pos=m.position();
    for(int i=0;i<2;++i){m.create_sequence(i);ref.create_sequence(i);}
    auto initial=m.decode_sequences({{0,1},{1,2}});auto prior=ref.decode_sequences({{0,1},{1,2}});
    std::vector<std::vector<std::int32_t>> proposals(2);auto cur=prior;
    for(int t=0;t<3;++t){std::vector<SequenceToken> batch;for(int i=0;i<2;++i){auto id=argmax(cur[i]);proposals[i].push_back(id);batch.push_back({std::uint64_t(i),id});}cur=ref.decode_sequences(batch);}
    auto wrong=proposals[1];wrong[1]=(wrong[1]+1)%m.vocab_size();
    auto result=verify_greedy_drafts_batched_depth(m,{{0,proposals[0],initial[0]},{1,wrong,initial[1]}});
    check(result[0].accepted==3 && result[1].accepted==1 && m.position()==default_pos);
    for(std::size_t i=0;i<cur[0].size();++i)check(std::abs(result[0].next_logits[i]-cur[0][i])<1e-5f);
    check(m.sequence_position(0)==4 && m.sequence_position(1)==2);
    // Failure after one sequence has committed must rewind every request, and
    // leave the default sequence unaffected.
    auto start0=m.sequence_position(0),start1=m.sequence_position(1);bool bad=false;
    try{verify_greedy_drafts_batched_depth(m,{{0,{result[0].next_token},result[0].next_logits},{1,std::vector<std::int32_t>(7,1),result[1].next_logits}});}catch(const std::invalid_argument&){bad=true;}
    check(bad && m.sequence_position(0)==start0 && m.sequence_position(1)==start1 && m.position()==default_pos);
    std::vector<float> ak,av,bk,bv;m.copy_kv_cache(0,ak,av);LlamaModel direct(path,8,1024*1024);direct.decode(3);direct.copy_kv_cache(0,bk,bv);check(ak==bk && av==bv);
    // Proposal with all mass on one token: force acceptance, rejection,
    // empty draft bonus, and invalid proposal; never commit correction.
    LlamaModel s(path,8,1024*1024),control(path,8,1024*1024);auto seed=s.decode(1);control.decode(1);
    auto token=argmax(seed);std::vector<double> q(s.vocab_size(),0);q[token]=1;
    auto accept=verify_sampled_draft_batched(s,{token},seed,{q},{0.0},0.3);check(accept.accepted==1 && s.position()==2);
    auto expected=control.decode(token);for(std::size_t i=0;i<expected.size();++i)check(std::abs(expected[i]-accept.next_logits[i])<1e-5f);
    s.rewind(1);auto reject=verify_sampled_draft_batched(s,{token},seed,{q},{0.999999999999},0.5);
    check(reject.accepted==0 && reject.next_token!=token && s.position()==1 && reject.next_logits==seed);
    auto bonus=verify_sampled_draft_batched(s,{},seed,{}, {},0.5);check(bonus.accepted==0 && s.position()==1 && bonus.next_token>=0);
    // Match a causal prefill, first-rejection rewind, returned logits and KV
    // against the existing serial verifier on the synthetic GGUF model.
    {LlamaModel parallel(path,8,1024*1024);auto parallel_seed=parallel.decode(1);ThreadPool pool(2);
     std::vector<int32_t> draft{token,token,token};std::vector<std::vector<double>> raw(3,q);std::vector<PreparedProposal> prepared;for(auto&v:raw)prepared.emplace_back(v);
     std::vector<double> uniforms{0.0,0.999999999999,0.0};auto a=verify_sampled_draft_batched(s,draft,seed,raw,uniforms,0.37);auto b=verify_sampled_draft_parallel(parallel,draft,parallel_seed,prepared,uniforms,0.37,pool);
     check(a.accepted==1 && b.accepted==a.accepted && b.next_token==a.next_token && b.next_logits==a.next_logits && s.position()==2 && parallel.position()==2);
     for(std::size_t layer=0;layer<2;++layer){std::vector<float> k,v,rk,rv;s.copy_kv_cache(layer,k,v);parallel.copy_kv_cache(layer,rk,rv);check(k==rk && v==rv);}
     s.rewind(1);parallel.rewind(1);
     auto all_serial=verify_sampled_draft_batched(s,draft,seed,raw,{0.,0.,0.},0.37);auto all_parallel=verify_sampled_draft_parallel(parallel,draft,parallel_seed,prepared,{0.,0.,0.},0.37,pool);
     check(all_serial.accepted==3 && all_parallel.accepted==3 && all_serial.next_token==all_parallel.next_token && all_serial.next_logits==all_parallel.next_logits);s.rewind(1);parallel.rewind(1);
     auto zero_serial=verify_sampled_draft_batched(s,{},seed,{}, {},0.37);auto zero_parallel=verify_sampled_draft_parallel(parallel,{},parallel_seed,{}, {},0.37,pool);check(zero_serial.next_token==zero_parallel.next_token && zero_parallel.accepted==0 && parallel.position()==1);
     auto bad_logits=parallel_seed;bad_logits[0]=std::numeric_limits<float>::quiet_NaN();bad=false;int observer_calls=0;
     auto throwing_observer=[](void* p,const char*,std::size_t,const float*,std::size_t){++*static_cast<int*>(p);throw std::runtime_error("injected observer failure");};
     parallel.set_tensor_observer(throwing_observer,&observer_calls);
     try{verify_sampled_draft_parallel(parallel,draft,bad_logits,prepared,uniforms,0.37,pool);}catch(const std::invalid_argument&){bad=true;}check(bad && parallel.position()==1 && observer_calls==0);
     bad=false;try{verify_sampled_draft_parallel(parallel,draft,parallel_seed,prepared,uniforms,0.37,pool);}catch(const std::runtime_error&){bad=true;}check(bad && parallel.position()==1 && observer_calls>0);parallel.set_tensor_observer(nullptr);
    }
    // Compare complete serial and parallel generation steps, including RNG,
    // stop behavior, every fixture layer's KV, and transactional failure.
    { LlamaModel ta(path,8,1024*1024),da(path,8,1024*1024),tb(path,8,1024*1024),db(path,8,1024*1024);ThreadPool pool(2);
      std::mt19937_64 ra(918273),rb=ra;
      for(int trial=0;trial<100;++trial){ta.reset();da.reset();tb.reset();db.reset();
        auto pa=ta.decode(1),qa=da.decode(1),pb=tb.decode(1),qb=db.decode(1);
        std::vector<std::int32_t> stops;if(trial%3==0)for(int i=0;i<8;++i)stops.push_back(i);
        auto a=speculative_depth_step(ta,da,pa,qa,trial%5,stops,ra);
        auto b=speculative_depth_step_parallel(tb,db,pb,qb,trial%5,stops,rb,pool);
        check(a.tokens==b.tokens && a.accepted==b.accepted && a.stopped==b.stopped && pa==pb && qa==qb && ra==rb);
        for(std::size_t layer=0;layer<2;++layer){std::vector<float> k,v,x,y;ta.copy_kv_cache(layer,k,v);tb.copy_kv_cache(layer,x,y);check(k==x && v==y);da.copy_kv_cache(layer,k,v);db.copy_kv_cache(layer,x,y);check(k==x && v==y);}
      }
      ta.reset();da.reset();auto pa=ta.decode(1),qa=da.decode(1);auto oldp=pa,oldq=qa;auto oldr=ra;bool failed=false;
      try{speculative_depth_step_parallel(ta,da,pa,qa,9,{},ra,pool);}catch(const std::exception&){failed=true;}
      check(failed && ta.position()==1 && da.position()==1 && pa==oldp && qa==oldq && ra==oldr);
      // Multi-step token budget, stop and whole-call rollback after partial work.
      ta.reset();da.reset();tb.reset();db.reset();pa=ta.decode(1);qa=da.decode(1);auto pb=tb.decode(1),qb=db.decode(1);ra.seed(123);rb=ra;
      auto result=speculative_generate_parallel(ta,da,pa,qa,6,3,{},ra,pool);std::vector<std::int32_t> expected;
      while(expected.size()<6){auto x=speculative_depth_step(tb,db,pb,qb,std::min<std::size_t>(3,5-expected.size()),{},rb);expected.insert(expected.end(),x.tokens.begin(),x.tokens.end());}
      check(result.tokens==expected && result.tokens.size()==6 && !result.stopped && pa==pb && qa==qb && ra==rb);
      ta.reset();da.reset();pa=ta.decode(1);qa=da.decode(1);oldp=pa;oldq=qa;oldr=ra;failed=false;
      std::vector<std::vector<float>> keys(4),values(4);for(std::size_t layer=0;layer<2;++layer){ta.copy_kv_cache(layer,keys[layer],values[layer]);da.copy_kv_cache(layer,keys[layer+2],values[layer+2]);}
      try{speculative_generate_parallel(ta,da,pa,qa,10,0,{},ra,pool);}catch(const std::exception&){failed=true;}
      check(failed && ta.position()==1 && da.position()==1 && pa==oldp && qa==oldq && ra==oldr);
      for(std::size_t layer=0;layer<2;++layer){std::vector<float> k,v;ta.copy_kv_cache(layer,k,v);check(k==keys[layer] && v==values[layer]);da.copy_kv_cache(layer,k,v);check(k==keys[layer+2] && v==values[layer+2]);}
      failed=false;try{speculative_generate_parallel(ta,da,pa,pa,1,0,{},ra,pool);}catch(const std::invalid_argument&){failed=true;}check(failed && ta.position()==1 && da.position()==1 && ra==oldr);
      std::vector<std::int32_t> allstops{0,1,2,3,4,5,6,7};auto stopped=speculative_generate_parallel(ta,da,pa,qa,6,3,allstops,ra,pool);check(stopped.stopped && stopped.tokens.size()==1);
      auto zero=speculative_generate_parallel(ta,da,pa,qa,0,3,{},ra,pool);check(zero.tokens.empty() && zero.steps==0);
    }
    q[token]=0;bad=false;try{verify_sampled_draft_batched(s,{token},seed,{q},{0.0},0.5);}catch(const std::invalid_argument&){bad=true;}check(bad && s.position()==1);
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
static void moe_occupancy_trace_test(const std::string& path) {
    using namespace engine::cpu;
    for(int threads:{1,2,3}) {
        LlamaModel traced(path,8,1024*1024),plain(path,8,1024*1024);traced.set_threads(threads);plain.set_threads(threads);
        for(int i=0;i<4;++i){traced.create_sequence(i);plain.create_sequence(i);}
        Trace tr;traced.set_trace(&tr);
        for(int tick=0;tick<3;++tick){std::vector<SequenceToken> batch;for(int i=0;i<4;++i)batch.push_back({std::uint64_t(i),std::int32_t((tick+i)%7+1)});check(traced.decode_sequences(batch)==plain.decode_sequences(batch));}
        // Two layers, three invocations, four tokens, four selected experts.
        check(tr.moe_routed_slots==96);
        std::uint64_t routed=0;for(std::size_t i=0;i<4;++i)routed+=(i+1)*tr.moe_expert_batch_histogram[i];
        check(tr.moe_expert_batch_histogram[4]==0 && routed==tr.moe_routed_slots);
        tr.clear();check(tr.moe_routed_slots==0);for(auto n:tr.moe_expert_batch_histogram)check(n==0);
        traced.set_trace(nullptr);
    }
}
static void cpu_expert_offload_test(const std::string& path) {
    using namespace engine::cpu;const auto meta=engine::gguf::inspect(path);std::uint64_t resident=0,total=0;
    for(const auto& t:meta.tensors){total+=t.byte_size;if(t.name.find("_exps.weight")==std::string::npos)resident+=t.byte_size;}
    check(resident<total);
    {LlamaModel hinted(path,8,resident,CpuExpertOffload{1<<20,true}),ref(path,8,total);
     check(hinted.decode(1)==ref.decode(1));hinted.wait_expert_prefetch();auto stats=hinted.expert_cache_stats();check(stats.prefetch_reads+stats.prefetch_hits>0);}
    bool too_small=false;try{LlamaModel eager(path,8,resident);}catch(const std::runtime_error&){too_small=true;}check(too_small);
    for(std::size_t capacity:{std::size_t(0),std::size_t(64),std::size_t(1<<20)})for(bool predict:{false,true})for(std::size_t threads:{1u,2u,4u}){
        LlamaModel disk(path,8,resident,CpuExpertOffload{capacity,predict}),ram(path,8,total);
        disk.set_threads(threads);ram.set_threads(threads);
        check(disk.prefill_all_logits({1,2,3})==ram.prefill_all_logits({1,2,3}));
        auto st=disk.expert_cache_stats();check(st.file_reads>0 && st.resident_bytes==0); // streaming prefill does not populate
        bool invalid=false;try{disk.prefetch_moe_experts(2,{0});}catch(const std::out_of_range&){invalid=true;}check(invalid);
        invalid=false;try{disk.prefetch_moe_experts(0,{9999});}catch(const std::out_of_range&){invalid=true;}check(invalid);
        // Even an arbitrary wrong lookahead may only affect I/O, not routing.
        disk.prefetch_moe_experts(0,{0});
        for(int i=0;i<3;++i){check(disk.decode(4+i)==ram.decode(4+i));for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;disk.copy_kv_cache(l,k,v);ram.copy_kv_cache(l,rk,rv);check(k==rk && v==rv);}}
        st=disk.expert_cache_stats();check(st.resident_bytes<=capacity && st.peak_resident_bytes<=capacity);
        if(capacity==(1u<<20)){check(st.hits>0);if(predict){disk.wait_expert_prefetch();st=disk.expert_cache_stats();check(st.prefetch_reads+st.prefetch_hits>0);}}
        disk.reset();ram.reset();for(int i=0;i<4;++i){disk.create_sequence(i);ram.create_sequence(i);}
        check(disk.decode_sequences({{0,1},{1,2},{2,3},{3,4}})==ram.decode_sequences({{0,1},{1,2},{2,3},{3,4}}));
        check(disk.prefill_sequences_all_logits({{0,{2,3}},{1,{4}}})==ram.prefill_sequences_all_logits({{0,{2,3}},{1,{4}}}));
        for(int i=0;i<4;++i)for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;disk.copy_sequence_kv(i,l,k,v);ram.copy_sequence_kv(i,l,rk,rv);check(k==rk && v==rv);}
    }
}
static void split_expert_test(const std::string& path) {
    using namespace engine::cpu;
    auto close=[](const std::vector<float>& a,const std::vector<float>& b){check(a.size()==b.size());for(std::size_t i=0;i<a.size();++i)check(std::isfinite(a[i]) && std::abs(a[i]-b[i])<1e-4f);};
    bool invalid=false;try{LlamaModel bad(path,8,1024*1024,CpuExpertOffload{1024,false,8,false});}catch(const std::invalid_argument&){invalid=true;}check(invalid);
    for(std::size_t split:{1u,4u,7u})for(std::size_t budget:{std::size_t(0),std::size_t(1<<20)})for(std::size_t threads:{1u,2u,4u}){
      LlamaModel a(path,8,1024*1024,CpuExpertOffload{budget,false,split,false}),b(path,8,1024*1024);
      a.set_threads(threads);b.set_threads(threads);close(a.prefill_all_logits({1,2,3}),b.prefill_all_logits({1,2,3}));
      for(int i=0;i<3;++i)close(a.decode(4+i),b.decode(4+i));
      for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;a.copy_kv_cache(l,k,v);b.copy_kv_cache(l,rk,rv);close(k,rk);close(v,rv);}
      for(int i=0;i<4;++i){a.create_sequence(i);b.create_sequence(i);}
      auto aa=a.decode_sequences({{0,1},{1,2},{2,3},{3,4}}),bb=b.decode_sequences({{0,1},{1,2},{2,3},{3,4}});for(int i=0;i<4;++i)close(aa[i],bb[i]);
      aa=a.prefill_sequences_all_logits({{0,{2,3}},{1,{4}}});bb=b.prefill_sequences_all_logits({{0,{2,3}},{1,{4}}});check(aa.size()==bb.size());for(std::size_t i=0;i<aa.size();++i)close(aa[i],bb[i]);
      check(a.expert_cache_stats().resident_bytes<=budget);
    }
}
static void cpu_expert_offload_io_failure_test(const std::string& path) {
    using namespace engine::cpu;
    {LlamaModel disk(path,8,1024*1024,CpuExpertOffload{0,false});disk.set_threads(2);
     {std::ofstream f(path,std::ios::binary|std::ios::trunc);f.put('x');check(bool(f));}
     bool failed=false;try{disk.decode(1);}catch(const std::runtime_error&){failed=true;}check(failed && disk.position()==0);
     for(int l=0;l<2;++l){std::vector<float> k,v;disk.copy_kv_cache(l,k,v);check(k.empty() && v.empty());}}
}
struct RouteCheck {std::size_t experts,used,calls=0;bool fail=false;};
static void route_check(void* p,std::size_t layer,const std::size_t* ids,std::size_t n,std::size_t used) {
    auto& st=*static_cast<RouteCheck*>(p);check(layer<2 && n>0 && used==st.used);
    for(std::size_t t=0;t<n;++t)for(std::size_t k=0;k<used;++k){check(ids[t*used+k]<st.experts);for(std::size_t j=0;j<k;++j)check(ids[t*used+j]!=ids[t*used+k]);}
    ++st.calls;if(st.fail)throw std::runtime_error("route observer test");
}
static void automatic_draft_lookahead_test(const std::string& path,std::size_t experts,std::size_t used) {
    using namespace engine::cpu;
    LlamaModel target(path,8,1024*1024,CpuExpertOffload{1<<20,false,0,true}),base(path,8,1024*1024,CpuExpertOffload{1<<20,false,0,false});
    LlamaModel draft(path,8,1024*1024),draft_base(path,8,1024*1024);std::vector<SpeculativeStream> a,b;
    for(int i=0;i<2;++i){target.create_sequence(i);base.create_sequence(i);draft.create_sequence(i);draft_base.create_sequence(i);
      auto p=target.prefill_sequence_all_logits(i,{1}),q=draft.prefill_sequence_all_logits(i,{1});
      auto bp=base.prefill_sequence_all_logits(i,{1}),bq=draft_base.prefill_sequence_all_logits(i,{1});a.push_back({std::uint64_t(i),p,q});b.push_back({std::uint64_t(i),bp,bq});}
    RouteCheck st{experts,used};draft.set_moe_route_observer(route_check,&st);std::mt19937_64 ra(321),rb(321);ThreadPool pa(2),pb(2);
    auto x=speculative_stream_step_fused(target,draft,a,2,{},ra,pa),y=speculative_stream_step_fused(base,draft_base,b,2,{},rb,pb);
    check(x.size()==y.size() && ra==rb && st.calls>0 && draft.moe_route_observer()==route_check && draft.moe_route_observer_user()==&st);
    check(target.expert_cache_stats().prefetch_reads+target.expert_cache_stats().prefetch_hits>0);
    for(std::size_t i=0;i<x.size();++i){check(x[i].tokens==y[i].tokens && x[i].accepted==y[i].accepted && x[i].stopped==y[i].stopped && a[i].target_logits==b[i].target_logits && a[i].draft_logits==b[i].draft_logits);
       for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;target.copy_sequence_kv(i,l,k,v);base.copy_sequence_kv(i,l,rk,rv);check(k==rk && v==rv);}}
    // Callback failures still restore the observer and transactional positions.
    st.fail=true;auto start=target.sequence_position(0);bool failed=false;try{speculative_stream_step_fused(target,draft,a,1,{},ra,pa);}catch(const std::runtime_error&){failed=true;}
    check(failed && target.sequence_position(0)==start && draft.sequence_position(0)==start && draft.moe_route_observer()==route_check);
    for(bool parallel:{false,true})for(std::size_t split:{0u,4u}){
      LlamaModel t(path,8,1024*1024,CpuExpertOffload{1<<20,false,split,true}),r(path,8,1024*1024,CpuExpertOffload{1<<20,false,split,false});
      LlamaModel d(path,8,1024*1024),rd(path,8,1024*1024);auto p=t.prefill({1}),q=d.prefill({1}),rp=r.prefill({1}),rq=rd.prefill({1});
      std::mt19937_64 g(471),rg(471);ThreadPool one(2),two(2);
      auto z=parallel?speculative_depth_step_parallel(t,d,p,q,2,{},g,one):speculative_depth_step(t,d,p,q,2,{},g);
      auto rz=parallel?speculative_depth_step_parallel(r,rd,rp,rq,2,{},rg,two):speculative_depth_step(r,rd,rp,rq,2,{},rg);
      check(z.tokens==rz.tokens && z.accepted==rz.accepted && z.stopped==rz.stopped && g==rg && p==rp && q==rq);
      check(t.expert_cache_stats().prefetch_reads+t.expert_cache_stats().prefetch_hits>0);
    }
    // Incompatible draft topology cannot provide useful layer/expert IDs.
    const auto other=path+".draft";make_model(other,8,true,2,experts==2?3:2,true);
    try{LlamaModel t(path,8,1024*1024,CpuExpertOffload{1<<20,false,0,true}),d(other,8,1024*1024);
        auto p=t.prefill({1}),q=d.prefill({1});std::mt19937_64 g(123);(void)speculative_depth_step(t,d,p,q,2,{},g);
        auto st2=t.expert_cache_stats();check(st2.prefetch_reads==0 && st2.prefetch_hits==0);
    }catch(...){std::remove(other.c_str());throw;}std::remove(other.c_str());
}
static void moe_top_k_cap_test(const std::string& path) {
    using namespace engine::cpu;
    // Cap >= expert_used is a no-op; must be bit-identical to the default.
    {
        LlamaModel ref(path,8,1024*1024),bounded(path,8,1024*1024),over(path,8,1024*1024);
        bounded.set_moe_top_k_cap(4);   // == expert_used (4): no-op
        over.set_moe_top_k_cap(8);      // > expert_used: no-op
        auto ref_logits=ref.prefill({1,2,3});
        check(ref_logits==bounded.prefill({1,2,3}) && ref_logits==over.prefill({1,2,3}));
        ref.reset();bounded.reset();over.reset();
        check(ref.decode(4)==bounded.decode(4) && ref.decode(4)==over.decode(4));
        // setter guard: any-position state must be reset first
        LlamaModel guarded(path,8,1024*1024);(void)guarded.prefill({1,2,3});
        bool threw=false;try{guarded.set_moe_top_k_cap(2);}catch(const std::logic_error&){threw=true;}
        check(threw);
    }
    // Cap below expert_used must change routing (output-changing flag),
    // report the executed (capped) routing to the observer, and be deterministic.
    {
        LlamaModel ref(path,8,1024*1024),capped(path,8,1024*1024);
        capped.set_moe_top_k_cap(2);
        RouteCheck st{8,2};capped.set_moe_route_observer(route_check,&st);
        auto ref_logits=ref.prefill({1,2,3});
        auto capped_logits=capped.prefill({1,2,3});
        check(ref_logits!=capped_logits);
        check(st.calls>=1 && st.used==2);
        auto capped_dec=capped.decode(4);  // capture post-decode state once
        // determinism across identical instances
        LlamaModel capped2(path,8,1024*1024);
        capped2.set_moe_top_k_cap(2);
        RouteCheck st2{8,2};capped2.set_moe_route_observer(route_check,&st2);
        auto capped2_logits=capped2.prefill({1,2,3});
        auto capped2_dec=capped2.decode(4);
        check(capped2_logits==capped_logits && capped2_dec==capped_dec);
    }
    // Cap at 1 keeps only the best-scoring expert per token.
    {
        LlamaModel cap1(path,8,1024*1024),ref(path,8,1024*1024);
        cap1.set_moe_top_k_cap(1);
        RouteCheck st{8,1};cap1.set_moe_route_observer(route_check,&st);
        auto r=cap1.prefill({1,2,3});auto z=ref.prefill({1,2,3});
        check(r!=z);check(st.used==1);
    }
}
static void head_screen_test(const std::string& path) {
    using namespace engine::cpu;
    // Standard 4-hidden fixture with a 32-token vocabulary.
    // K=0 (unset) and K=vocab re-rank everything: bit-identical to the plain head.
    {
        make_model(path,8,false,2,2,false,32);
        LlamaModel ref(path,8,1024*1024),screen(path,8,1024*1024);
        screen.set_head_screen(true);                  // K defaults to 128 -> clamped to vocab(32)
        auto ref_logits=ref.prefill({1,2,3});
        auto screen_logits=screen.prefill({1,2,3});
        check(ref_logits==screen_logits);
        screen.reset();
        screen.set_head_screen_candidates(32);          // == vocab: full re-rank
        auto full=screen.prefill({1,2,3});
        check(full==ref_logits);
        screen.reset();
        screen.set_head_screen_candidates(4);           // partial: must differ from the plain head
        auto partial=screen.prefill({1,2,3});
        check(partial!=ref_logits);
        // determinism across identical instances (same K, same weights)
        LlamaModel screen2(path,8,1024*1024);
        screen2.set_head_screen(true);screen2.set_head_screen_candidates(4);
        auto det=screen2.prefill({1,2,3});
        check(det==partial);
        // setter guards
        LlamaModel guarded(path,8,1024*1024);(void)guarded.prefill({1,2,3});
        bool threw=false;try{guarded.set_head_screen(true);}catch(const std::logic_error&){threw=true;}
        check(threw);threw=false;try{guarded.set_head_screen_candidates(4);}catch(const std::logic_error&){threw=true;}
        check(threw);
    }
}
static void route_observer_test(const std::string& path,std::size_t experts,std::size_t used) {
    using namespace engine::cpu;LlamaModel observed(path,8,1024*1024),reference(path,8,1024*1024);RouteCheck st{experts,used};
    observed.set_threads(2);reference.set_threads(2);observed.set_moe_route_observer(route_check,&st);
    check(observed.prefill_all_logits({1,2,3})==reference.prefill_all_logits({1,2,3}));check(st.calls==2);
    check(observed.decode(4)==reference.decode(4));check(st.calls==4);
    st.fail=true;bool failed=false;try{observed.decode(5);}catch(const std::runtime_error&){failed=true;}
    check(failed && observed.position()==4);st.fail=false;
    check(observed.decode(5)==reference.decode(5));observed.set_moe_route_observer(nullptr);auto calls=st.calls;
    check(observed.decode(6)==reference.decode(6) && st.calls==calls);
    LlamaModel a(path,8,1024*1024),b(path,8,1024*1024);a.set_moe_route_observer(route_check,&st);a.set_threads(2);b.set_threads(2);
    for(int i=0;i<4;++i){a.create_sequence(i);b.create_sequence(i);}
    check(a.decode_sequences({{0,1},{1,2},{2,3},{3,4}})==b.decode_sequences({{0,1},{1,2},{2,3},{3,4}}));check(st.calls==calls+2);
    check(a.prefill_sequences_all_logits({{0,{1,2}},{1,{3}}})==b.prefill_sequences_all_logits({{0,{1,2}},{1,{3}}}));check(st.calls==calls+4);
}
static void moe_scratch_test(const std::string& path) {
    using namespace engine::cpu;
    for(std::size_t threads:{2u,3u,4u}){
        LlamaModel reuse(path,8,1024*1024),ref(path,8,1024*1024);reuse.set_threads(threads);ref.set_threads(threads);
        reuse.set_moe_scratch_limit(1<<20);for(int i=0;i<4;++i){reuse.create_sequence(i);ref.create_sequence(i);}
        for(int tick=0;tick<3;++tick){std::vector<SequenceToken> b;for(int i=0;i<4;++i)b.push_back({std::uint64_t(i),std::int32_t(1+(i+tick)%7)});check(reuse.decode_sequences(b)==ref.decode_sequences(b));
            auto st=reuse.moe_scratch_stats();check(st.limit_bytes==(1u<<20) && st.retained_bytes>0 && st.retained_bytes<=st.limit_bytes && st.peak_bytes>=st.retained_bytes && st.peak_bytes<=st.limit_bytes);}
        check(reuse.moe_scratch_stats().reused_calls>0);
        for(int i=0;i<4;++i)for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;reuse.copy_sequence_kv(i,l,k,v);ref.copy_sequence_kv(i,l,rk,rv);check(k==rk && v==rv);}
        // One-byte budget forces eviction; ephemeral execution still matches.
        reuse.set_moe_scratch_limit(1);check(reuse.moe_scratch_stats().retained_bytes==0 && reuse.moe_scratch_stats().peak_bytes==0);
        check(reuse.decode_sequences({{0,1},{1,2}})==ref.decode_sequences({{0,1},{1,2}}));
        auto st=reuse.moe_scratch_stats();check(st.limit_bytes==1 && st.retained_bytes==0 && st.evictions>0);
        reuse.set_moe_scratch_limit(1<<20);check(reuse.decode_sequences({{0,2},{1,3}})==ref.decode_sequences({{0,2},{1,3}}));
        reuse.set_moe_scratch_limit(0);st=reuse.moe_scratch_stats();check(!st.limit_bytes && !st.retained_bytes && !st.peak_bytes && !st.reused_calls);
        check(reuse.decode_sequences({{0,3},{1,4}})==ref.decode_sequences({{0,3},{1,4}}));
    }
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
static void scheduled_sampling_test(const std::string& path) {
    using namespace engine::cpu;
    LlamaModel target(path,8,1024*1024), draft(path,8,1024*1024), ref(path,8,1024*1024);
    for(int i=0;i<2;++i){target.create_sequence(i);draft.create_sequence(i);ref.create_sequence(i);}
    auto a=target.decode_sequences({{0,1},{1,2}}),b=draft.decode_sequences({{0,1},{1,2}});
    ref.decode_sequences({{0,1},{1,2}});
    std::vector<SpeculativeStream> streams={{0,a[0],b[0]},{1,a[1],b[1]}};std::mt19937_64 rng(17);
    auto result=speculative_stream_step(target,draft,streams,2,{},rng);
    for(int i=0;i<2;++i){check(result[i].accepted==2 && result[i].tokens.size()==3 && !result[i].stopped);for(auto t:result[i].tokens)ref.decode_sequences({{std::uint64_t(i),t}});check(target.sequence_position(i)==4 && draft.sequence_position(i)==4);for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;target.copy_sequence_kv(i,l,k,v);ref.copy_sequence_kv(i,l,rk,rv);check(k==rk && v==rv);}}
    auto before=streams;auto saved=rng;bool bad=false;
    try{speculative_stream_step(target,draft,streams,8,{},rng);}catch(const std::out_of_range&){bad=true;}
    check(bad && target.sequence_position(0)==4 && draft.sequence_position(1)==4 && rng==saved && streams[0].target_logits==before[0].target_logits);
    auto stopped=speculative_stream_step(target,draft,streams,1,{0,1,2,3,4,5,6,7},rng);
    check(stopped[0].stopped && stopped[0].tokens.size()==1 && stopped[1].stopped && stopped[1].tokens.size()==1);
    bad=false;try{speculative_stream_step(target,target,streams,1,{},rng);}catch(const std::invalid_argument&){bad=true;}check(bad);
    // Force q to propose token 0 and p to reject it in favor of 1. This
    // tests correction, shared batch commit and cache synchronization.
    for(auto& x:streams){x.target_logits.assign(8,-1000);x.target_logits[1]=1000;x.draft_logits.assign(8,-1000);x.draft_logits[0]=1000;}
    auto rejected=speculative_stream_step(target,draft,streams,2,{},rng);
    for(int i=0;i<2;++i){check(rejected[i].accepted==0 && rejected[i].tokens==std::vector<std::int32_t>{1});check(target.sequence_position(i)==6 && draft.sequence_position(i)==6);}
    // Repeated complete scheduler draws with distinct target/draft distributions.
    // Initial logits are injected intentionally to give a known distribution.
    int histogram[3]={};
    for(int trial=0;trial<2000;++trial){
        target.reset_sequence(0);draft.reset_sequence(0);
        target.decode_sequences({{0,1}});draft.decode_sequences({{0,1}});
        SpeculativeStream x{0,std::vector<float>(8,-1000),std::vector<float>(8,-1000)};
        x.target_logits[0]=std::log(0.1f);x.target_logits[1]=std::log(0.3f);x.target_logits[2]=std::log(0.6f);
        x.draft_logits[0]=std::log(0.6f);x.draft_logits[1]=std::log(0.3f);x.draft_logits[2]=std::log(0.1f);
        std::vector<SpeculativeStream> one{x};auto r=speculative_stream_step(target,draft,one,1,{0,1,2},rng);
        check(r[0].stopped && r[0].tokens.size()==1);++histogram[r[0].tokens[0]];
    }
    check(std::abs(histogram[0]/2000.0-0.1)<0.04 && std::abs(histogram[1]/2000.0-0.3)<0.04 && std::abs(histogram[2]/2000.0-0.6)<0.04);
}
static void stream_generation_test(const std::string& path) {
    using namespace engine::cpu;
    LlamaModel target(path,8,1024*1024),draft(path,8,1024*1024),rt(path,8,1024*1024),rd(path,8,1024*1024);
    for(int i=0;i<3;++i){target.create_sequence(i);draft.create_sequence(i);rt.create_sequence(i);rd.create_sequence(i);}
    std::vector<SequenceToken> initial{{0,1},{1,2},{2,3}};
    auto a=target.decode_sequences(initial),b=draft.decode_sequences(initial);
    auto ra=rt.decode_sequences(initial),rb=rd.decode_sequences(initial);
    std::vector<SpeculativeStream> streams,reference;
    for(int i=0;i<3;++i){streams.push_back({std::uint64_t(i),a[i],b[i]});reference.push_back({std::uint64_t(i),ra[i],rb[i]});}
    std::mt19937_64 rng(921),ref_rng=rng;
    auto result=speculative_generate_streams(target,draft,streams,{5,3,0},2,{},rng);
    std::vector<SpeculativeStream> group{reference[0],reference[1]};
    auto first=speculative_stream_step(rt,rd,group,2,{},ref_rng);
    reference[0]=group[0];reference[1]=group[1];group={reference[0]};
    auto second=speculative_stream_step(rt,rd,group,1,{},ref_rng);reference[0]=group[0];
    auto combined=first[0].tokens;combined.insert(combined.end(),second[0].tokens.begin(),second[0].tokens.end());
    check(result[0].tokens==combined && result[1].tokens==first[1].tokens && result[2].tokens.empty());
    check(result[0].accepted==first[0].accepted+second[0].accepted && result[0].steps==2 && result[1].steps==1 && result[2].steps==0 && rng==ref_rng);
    for(int i=0;i<3;++i){check(streams[i].target_logits==reference[i].target_logits && streams[i].draft_logits==reference[i].draft_logits);
        check(target.sequence_position(i)==rt.sequence_position(i) && draft.sequence_position(i)==rd.sequence_position(i));
        for(int layer=0;layer<2;++layer){std::vector<float> k,v,rk,rv;target.copy_sequence_kv(i,layer,k,v);rt.copy_sequence_kv(i,layer,rk,rv);check(k==rk && v==rv);draft.copy_sequence_kv(i,layer,k,v);rd.copy_sequence_kv(i,layer,rk,rv);check(k==rk && v==rv);}}
    auto saved=streams;auto saved_rng=rng;std::vector<std::size_t> positions;for(int i=0;i<3;++i)positions.push_back(target.sequence_position(i));
    // Stream 0 completes a depth-zero group before stream 1 eventually runs
    // out of context; both models and all streams must return to entry state.
    bool bad=false;try{speculative_generate_streams(target,draft,streams,{1,5,0},2,{},rng);}catch(const std::out_of_range&){bad=true;}
    check(bad && rng==saved_rng);for(int i=0;i<3;++i){check(target.sequence_position(i)==positions[i] && draft.sequence_position(i)==positions[i]);check(streams[i].target_logits==saved[i].target_logits && streams[i].draft_logits==saved[i].draft_logits);
        for(int layer=0;layer<2;++layer){std::vector<float> k,v,rk,rv;target.copy_sequence_kv(i,layer,k,v);rt.copy_sequence_kv(i,layer,rk,rv);check(k==rk && v==rv);draft.copy_sequence_kv(i,layer,k,v);rd.copy_sequence_kv(i,layer,rk,rv);check(k==rk && v==rv);}}
    bad=false;try{speculative_generate_streams(target,draft,streams,{1},2,{},rng);}catch(const std::invalid_argument&){bad=true;}check(bad && rng==saved_rng);
    auto stops=speculative_generate_streams(target,draft,streams,{1,1,0},0,{0,1,2,3,4,5,6,7},rng);
    check(stops[0].stopped && stops[1].stopped && stops[0].tokens.size()==1 && stops[1].tokens.size()==1 && stops[2].tokens.empty());
}
static void fused_stream_test(const std::string& path) {
    using namespace engine::cpu;
    LlamaModel fused(path,8,1024*1024),reference(path,8,1024*1024);
    for(int i=0;i<3;++i){fused.create_sequence(i);reference.create_sequence(i);}
    for(int i=0;i<3;++i)for(int j=0;j<=i;++j){fused.decode_sequences({{std::uint64_t(i),j+1}});reference.decode_sequences({{std::uint64_t(i),j+1}});}
    std::vector<SequenceTokens> chunks{{0,{2,3,4}},{1,{4}},{2,{5,6}}};
    Trace fused_trace;fused.set_trace(&fused_trace);auto actual=fused.prefill_sequences_all_logits(chunks);fused.set_trace(nullptr);
    check(fused_trace.entries[static_cast<std::size_t>(TraceOp::Query)].calls==2);std::size_t row=0;
    for(const auto& chunk:chunks){auto ref=reference.prefill_sequence_all_logits(chunk.sequence_id,chunk.tokens);
        for(std::size_t j=0;j<chunk.tokens.size();++j,++row)for(std::size_t v=0;v<8;++v)check(std::abs(actual[row][v]-ref[j*8+v])<1e-5f);}
    check(row==6);
    for(int i=0;i<3;++i){check(fused.sequence_position(i)==reference.sequence_position(i));for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;fused.copy_sequence_kv(i,l,k,v);reference.copy_sequence_kv(i,l,rk,rv);check(k.size()==rk.size() && v.size()==rv.size());for(std::size_t j=0;j<k.size();++j)check(std::abs(k[j]-rk[j])<1e-5f && std::abs(v[j]-rv[j])<1e-5f);}}
    auto bad=false;try{fused.prefill_sequences_all_logits({{0,{1}},{0,{2}}});}catch(const std::invalid_argument&){bad=true;}check(bad);
    bad=false;try{fused.prefill_sequences_all_logits({{0,{1}},{1,{0,1,2,3,4,5,6,7}}});}catch(const std::out_of_range&){bad=true;}check(bad && fused.sequence_position(0)==4 && fused.sequence_position(1)==3);
    auto observer=[](void*,const char* name,std::size_t layer,const float*,std::size_t){if(layer==1 && std::string(name)=="ffn_norm")throw std::runtime_error("injected observer failure");};
    fused.set_tensor_observer(observer);bad=false;try{fused.prefill_sequences_all_logits({{0,{1,2}},{1,{2}}});}catch(const std::runtime_error&){bad=true;}fused.set_tensor_observer(nullptr);
    check(bad);for(int i=0;i<3;++i){check(fused.sequence_position(i)==reference.sequence_position(i));for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;fused.copy_sequence_kv(i,l,k,v);reference.copy_sequence_kv(i,l,rk,rv);for(std::size_t j=0;j<k.size();++j)check(std::abs(k[j]-rk[j])<1e-5f && std::abs(v[j]-rv[j])<1e-5f);}}
    // Same weights, identical prefixes: all proposals accept. Replay each
    // resulting sequence independently and check both models' KV and logits.
    LlamaModel target(path,8,1024*1024),draft(path,8,1024*1024),replay(path,8,1024*1024);ThreadPool pool(2);
    for(int i=0;i<3;++i){target.create_sequence(i);draft.create_sequence(i);replay.create_sequence(i);}
    auto p=target.decode_sequences({{0,1},{1,2},{2,3}}),q=draft.decode_sequences({{0,1},{1,2},{2,3}});replay.decode_sequences({{0,1},{1,2},{2,3}});
    std::vector<SpeculativeStream> streams{{0,p[0],q[0]},{1,p[1],q[1]},{2,p[2],q[2]}};std::mt19937_64 rng(938);
    auto out=speculative_stream_step_fused(target,draft,streams,2,{},rng,pool);
    for(int i=0;i<3;++i){check(out[i].accepted==2 && out[i].tokens.size()==3);std::vector<float> last;for(auto t:out[i].tokens)last=replay.decode_sequences({{std::uint64_t(i),t}})[0];
        for(std::size_t j=0;j<last.size();++j)check(std::abs(last[j]-streams[i].target_logits[j])<1e-5f && std::abs(last[j]-streams[i].draft_logits[j])<1e-5f);
        for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;target.copy_sequence_kv(i,l,k,v);replay.copy_sequence_kv(i,l,rk,rv);for(std::size_t j=0;j<k.size();++j)check(std::abs(k[j]-rk[j])<1e-5f && std::abs(v[j]-rv[j])<1e-5f);}}
    auto saved=streams;auto gen=rng;bad=false;try{speculative_generate_streams_fused(target,draft,streams,{1,5,0},2,{},rng,pool);}catch(const std::out_of_range&){bad=true;}
    check(bad && rng==gen);for(int i=0;i<3;++i){check(target.sequence_position(i)==4 && draft.sequence_position(i)==4 && streams[i].target_logits==saved[i].target_logits && streams[i].draft_logits==saved[i].draft_logits);
        for(int l=0;l<2;++l){std::vector<float> k,v,rk,rv;replay.copy_sequence_kv(i,l,rk,rv);
            target.copy_sequence_kv(i,l,k,v);check(k.size()==rk.size());for(std::size_t j=0;j<k.size();++j)check(std::abs(k[j]-rk[j])<1e-5f && std::abs(v[j]-rv[j])<1e-5f);
            draft.copy_sequence_kv(i,l,k,v);check(k.size()==rk.size());for(std::size_t j=0;j<k.size();++j)check(std::abs(k[j]-rk[j])<1e-5f && std::abs(v[j]-rv[j])<1e-5f);}}
    for(auto& x:streams){x.target_logits.assign(8,-1000);x.target_logits[1]=1000;x.draft_logits.assign(8,-1000);x.draft_logits[0]=1000;}
    auto rejected=speculative_stream_step_fused(target,draft,streams,2,{1},rng,pool);
    for(int i=0;i<3;++i)check(rejected[i].accepted==0 && rejected[i].stopped && rejected[i].tokens==std::vector<std::int32_t>{1} && target.sequence_position(i)==5 && draft.sequence_position(i)==5);
    auto zero=speculative_generate_streams_fused(target,draft,streams,{1,0,2},0,{},rng,pool);
    check(zero[0].tokens.size()==1 && zero[1].tokens.empty() && zero[2].tokens.size()==2);
    // Heterogeneous draft lengths: stream 0 proposes a stop immediately;
    // stream 1 proposes a non-stop token and can continue independently.
    for(int i=0;i<2;++i){target.reset_sequence(i);draft.reset_sequence(i);}
    target.decode_sequences({{0,1},{1,2}});draft.decode_sequences({{0,1},{1,2}});
    std::vector<SpeculativeStream> mixed{{0,std::vector<float>(8,-1000),std::vector<float>(8,-1000)},
                                         {1,std::vector<float>(8,-1000),std::vector<float>(8,-1000)}};
    mixed[0].target_logits[0]=mixed[0].draft_logits[0]=1000;
    mixed[1].target_logits[1]=mixed[1].draft_logits[1]=1000;
    auto mixed_result=speculative_stream_step_fused(target,draft,mixed,2,{0},rng,pool);
    check(mixed_result[0].accepted==1 && mixed_result[0].stopped && mixed_result[0].tokens==std::vector<std::int32_t>{0});
    check(mixed_result[1].accepted>=1 && mixed_result[1].tokens.size()>=2 && target.sequence_position(0)==2 && draft.sequence_position(0)==2);
    int histogram[3]={};
    for(int trial=0;trial<2000;++trial){target.reset_sequence(0);draft.reset_sequence(0);target.decode_sequences({{0,1}});draft.decode_sequences({{0,1}});
        SpeculativeStream x{0,std::vector<float>(8,-1000),std::vector<float>(8,-1000)};
        x.target_logits[0]=std::log(.1f);x.target_logits[1]=std::log(.3f);x.target_logits[2]=std::log(.6f);
        x.draft_logits[0]=std::log(.6f);x.draft_logits[1]=std::log(.3f);x.draft_logits[2]=std::log(.1f);
        std::vector<SpeculativeStream> one{x};auto r=speculative_stream_step_fused(target,draft,one,1,{0,1,2},rng,pool);
        check(r[0].stopped && r[0].tokens.size()==1);++histogram[r[0].tokens[0]];}
    check(std::abs(histogram[0]/2000.-.1)<.04 && std::abs(histogram[1]/2000.-.3)<.04 && std::abs(histogram[2]/2000.-.6)<.04);
}
int main(int argc,char** argv) {
    if(argc==3 && std::string(argv[1])=="--make-reference-fixture"){
        try{make_model(argv[2],256,false,2,2,false,256,true);return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc==3 && std::string(argv[1])=="--make-quant-split-moe-fixture"){
        try{make_model(argv[2],8,true,4,8,false,8,true,false,true,true);return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc==3 && std::string(argv[1])=="--make-quant-moe-fixture"){
        try{make_model(argv[2],8,true,4,8,false,8,true,false,true);return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc==3 && std::string(argv[1])=="--make-moe-fixture"){
        try{make_model(argv[2],256,true,4,8,true,256);return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc==3 && std::string(argv[1])=="--make-sampler-fixture"){
        try{make_model(argv[2],64,false,2,2,false,32000);return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
    if(argc!=1){std::cerr<<"usage: llama_model_test [--make-sampler-fixture PATH | --make-moe-fixture PATH | --make-reference-fixture PATH]\n";return 2;}
    const std::string path="llama_model_fixture.tmp";
    try {
        make_model(path);
        { engine::cpu::LlamaModel split(path,8,1024*1024),reference(path,8,1024*1024);split.set_threads(2);split.set_split_history_attention(true);
          for(int i=0;i<7;++i){auto a=split.decode(1+i%7),b=reference.decode(1+i%7);check(a.size()==b.size());for(std::size_t j=0;j<a.size();++j)check(std::abs(a[j]-b[j])<1e-6f);}
          split.rewind(3);reference.rewind(3);auto a=split.decode(4),b=reference.decode(4);for(std::size_t j=0;j<a.size();++j)check(std::abs(a[j]-b[j])<1e-6f);
          split.reset();reference.reset();a=split.decode(2);b=reference.decode(2);for(std::size_t j=0;j<a.size();++j)check(std::abs(a[j]-b[j])<1e-6f);
        }
        // Force the quantized general-top-k graph and its multi-worker path.
        make_model(path,8,true,4,8,false,8,false,false,true);
        {engine::cpu::LlamaModel serial(path,8,8<<20),parallel(path,8,8<<20),fp(path,8,8<<20);
         serial.set_ggml_q8_activations(true);parallel.set_ggml_q8_activations(true);parallel.set_threads(4);
         engine::cpu::Trace trace;parallel.set_trace(&trace);double max_diff_fp=0;
         for(int t=0;t<5;++t){auto a=serial.decode(1+t),b=parallel.decode(1+t),c=fp.decode(1+t);for(std::size_t j=0;j<a.size();++j){check(std::abs(a[j]-b[j])<1e-6f);max_diff_fp=std::max(max_diff_fp,std::abs(double(a[j])-c[j]));}}
         check(max_diff_fp>1e-7);
         for(std::size_t budget:{std::size_t(0),std::size_t(1<<20)}){engine::cpu::LlamaModel cached(path,8,8<<20,engine::cpu::CpuExpertOffload{budget,false});cached.set_ggml_q8_activations(true);cached.set_threads(4);serial.reset();for(int token:{1,2,3,4}){auto a=serial.decode(token),b=cached.decode(token);for(std::size_t j=0;j<a.size();++j)check(std::abs(a[j]-b[j])<1e-6f);}check(cached.expert_cache_stats().file_reads>0);}
         serial.reset();parallel.reset();for(int token:{1,2,3,4,5}){serial.decode(token);parallel.decode(token);}serial.rewind(2);parallel.rewind(2);auto a=serial.decode(3),b=parallel.decode(3);for(std::size_t j=0;j<a.size();++j)check(std::abs(a[j]-b[j])<1e-6f);
         serial.reset();parallel.reset();a=serial.prefill({1,2,3});b=parallel.prefill({1,2,3});for(std::size_t j=0;j<a.size();++j)check(std::abs(a[j]-b[j])<1e-6f);
        }
        // Split aligned Q8_0 experts: compare the exact same weights and
        // activation policy against unsplit resident execution for both paths.
        for(auto shape:{std::pair<unsigned,unsigned>{2,2},{8,4}}){
            make_model(path,8,true,shape.second,shape.first,false,8,false,false,true,true);
            for(std::size_t budget:{std::size_t(0),std::size_t(1<<20)}){
                engine::cpu::LlamaModel reference(path,8,8<<20),split(path,8,8<<20,engine::cpu::CpuExpertOffload{budget,false,32}),fp(path,8,8<<20,engine::cpu::CpuExpertOffload{budget,false,32});
                reference.set_ggml_q8_activations(true);split.set_ggml_q8_activations(true);split.set_threads(4);double changed=0;
                for(int token:{1,2,3,4}){auto a=reference.decode(token),b=split.decode(token),c=fp.decode(token);for(std::size_t j=0;j<a.size();++j){check(a[j]==b[j]);changed=std::max(changed,std::abs(double(b[j])-c[j]));}}
                check(changed>1e-7 && split.expert_cache_stats().file_reads>0);
                reference.rewind(2);split.rewind(2);auto a=reference.decode(3),b=split.decode(3);for(std::size_t j=0;j<a.size();++j)check(a[j]==b[j]);
                reference.reset();split.reset();a=reference.prefill({1,2,3});b=split.prefill({1,2,3});for(std::size_t j=0;j<a.size();++j)check(a[j]==b[j]);
            }
        }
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
        // Exercise the opt-in verifier on decoder-produced logits and commit
        // its correction into a separate model; replay in another instance.
        {engine::cpu::LlamaModel sampling(path,4,1024*1024),replay(path,4,1024*1024);auto actual=sampling.prefill({1,2});auto token=std::min_element(actual.begin(),actual.end())-actual.begin();
         std::vector<double> q(8,0.5/8);q[token]+=0.5;engine::cpu::PreparedProposal prepared(q);
         auto out=engine::cpu::gumbel_logits_decision(actual,prepared,std::int32_t(token),0.9999,19,12,3);check(!out.accepted && out.token>=0 && out.token<8);
         auto next=sampling.decode(out.token),reference=replay.prefill({1,2,out.token});check(next.size()==reference.size() && sampling.position()==3);for(std::size_t i=0;i<next.size();++i)check(std::abs(next[i]-reference[i])<1e-5f);}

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
        speculative_test(path);batched_verifier_test(path);sampled_and_multisequence_test(path);scheduled_sampling_test(path);stream_generation_test(path);fused_stream_test(path);
        // Qwen3 MoE: query width differs from embedding width, per-head Q/K
        // norms and NeoX rotary layout. Exercise sequence lifecycle and prefill.
        make_model(path,8,true,2,3,true);continuous_test(path);speculative_test(path);batched_verifier_test(path);sampled_and_multisequence_test(path);scheduled_sampling_test(path);stream_generation_test(path);fused_stream_test(path);
        engine::cpu::LlamaModel qm(path,8,1024*1024);
        auto qp=qm.prefill({1,2,3});std::vector<float> qk,qv;qm.copy_kv_cache(0,qk,qv);
        qm.reset();qm.decode(1);qm.decode(2);auto qs=qm.decode(3);
        for(std::size_t i=0;i<qp.size();++i)check(std::abs(qp[i]-qs[i])<1e-5f);
        std::vector<float> qsk,qsv;qm.copy_kv_cache(0,qsk,qsv);check(qk.size()==12 && qk.size()==qsk.size());
        for(std::size_t i=0;i<qk.size();++i)check(std::abs(qk[i]-qsk[i])<1e-5f && std::abs(qv[i]-qsv[i])<1e-5f);
        qm.reset();qm.set_prefill_attention(engine::cpu::PrefillAttention::TiledOnline);auto qt=qm.prefill({1,2,3});
        for(std::size_t i=0;i<qp.size();++i)check(std::abs(qp[i]-qt[i])<1e-5f);
        qm.reset();qm.decode(1);auto qprefix=qm.prefill({2,3});
        for(std::size_t i=0;i<qp.size();++i)check(std::abs(qp[i]-qprefix[i])<1e-5f);
        // Unknown architecture-specific metadata must not be silently ignored.
        {std::ifstream in(path,std::ios::binary);Bytes bytes((std::istreambuf_iterator<char>(in)),{});
         const std::string key="qwen3moe.rope.freq_base";auto it=std::search(bytes.begin(),bytes.end(),key.begin(),key.end());check(it!=bytes.end());
         *(it+key.size()-1)='x';std::ofstream out(path,std::ios::binary|std::ios::trunc);out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());check(bool(out));}
        bool rejected_qwen=false;try{engine::cpu::LlamaModel bad_model(path,8,1024*1024);}catch(const std::runtime_error&){rejected_qwen=true;}check(rejected_qwen);
        // Hadamard-folded GGUF must fail closed until basis transforms are wired.
        make_model(path,8,false,2,2,false,8,false,true);
        bool rejected_prism=false;try{engine::cpu::LlamaModel bad(path,8,1024*1024);}catch(const std::runtime_error& e){rejected_prism=std::string(e.what()).find("prism.hadamard")!=std::string::npos;}check(rejected_prism);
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
        make_model(path,8,true);continuous_test(path);route_observer_test(path,2,2);cpu_expert_offload_test(path);split_expert_test(path);automatic_draft_lookahead_test(path,2,2);engine::cpu::LlamaModel mm(path,8,1024*1024);
        { // The two-expert single-token parallel path must match serial routing,
          // logits and KV state, including resets and mixed prefill/decode.
          engine::cpu::LlamaModel serial(path,8,1024*1024),parallel(path,8,1024*1024);
          serial.set_threads(1);parallel.set_threads(2);
          for(int round=0;round<3;++round){serial.reset();parallel.reset();
            if(round==1)check(serial.prefill({1,2})==parallel.prefill({1,2}));
            for(int t=0;t<5;++t)check(serial.decode((t+round)%8)==parallel.decode((t+round)%8));
            std::vector<float> ak,av,bk,bv;serial.copy_kv_cache(0,ak,av);parallel.copy_kv_cache(0,bk,bv);check(ak==bk && av==bv);
          }
        }
        auto mb=mm.prefill({1,2,3});std::vector<float> mk,mv;mm.copy_kv_cache(0,mk,mv);
        mm.reset();(void)mm.decode(1);(void)mm.decode(2);auto ms=mm.decode(3);
        for(std::size_t i=0;i<mb.size();++i)check(std::abs(mb[i]-ms[i])<1e-6f);
        std::vector<float> sk,sv;mm.copy_kv_cache(0,sk,sv);check(sk.size()==mk.size());for(std::size_t i=0;i<sk.size();++i)check(std::abs(sk[i]-mk[i])<1e-6f && std::abs(sv[i]-mv[i])<1e-6f);
        mm.reset();state.should_throw=true;state.throw_stage="ffn_moe_out";mm.set_tensor_observer(observer,&state);observer_failed=false;try{mm.prefill({1,2});}catch(const std::runtime_error&){observer_failed=true;}check(observer_failed && mm.position()==0);mm.copy_kv_cache(0,sk,sv);check(sk.empty() && sv.empty());
        make_model(path,8,true,1);continuous_test(path);
        make_model(path,8,true,2,3);continuous_test(path);
        // Parallel routed experts: compare against single-thread instances over
        // mixed batches, KV, rewinds, error rollback, and both architectures.
        make_model(path,8,true,4,8);continuous_test(path);moe_occupancy_trace_test(path);moe_scratch_test(path);route_observer_test(path,8,4);cpu_expert_offload_test(path);split_expert_test(path);automatic_draft_lookahead_test(path,8,4);moe_top_k_cap_test(path);
        make_model(path,8,true,4,8,true);continuous_test(path);batched_verifier_test(path);moe_scratch_test(path);route_observer_test(path,8,4);cpu_expert_offload_test(path);split_expert_test(path);automatic_draft_lookahead_test(path,8,4);
        head_screen_test(path+".screen");
        ;
        {engine::cpu::LlamaModel serial(path,8,1024*1024),parallel(path,8,1024*1024);
         for(std::size_t threads:{2u,3u,4u,7u}){parallel.set_threads(threads);
          for(const auto& ids:std::vector<std::vector<std::int32_t>>{{1},{1,2,3,4},{7,6,5,4,3,2,1}}){
             serial.reset();parallel.reset();auto a=serial.prefill(ids),b=parallel.prefill(ids);check(a==b);
             for(std::size_t layer=0;layer<2;++layer){std::vector<float> ak,av,bk,bv;serial.copy_kv_cache(layer,ak,av);parallel.copy_kv_cache(layer,bk,bv);check(ak==bk && av==bv);}
          }
         }}
        make_model(path,8,true,4,8);cpu_expert_offload_io_failure_test(path);
        make_model(path,8,true,0);bad=false;try{engine::cpu::LlamaModel unsupported(path,8,1024*1024);}catch(const std::runtime_error&){bad=true;}check(bad);
        // Automatic two-thread prefill scheduling is exactly equivalent to
        // disabling it, including boundary lengths and committed KV state.
        make_model(path,32);
        for(std::size_t n:{15u,16u,17u,32u}) {
            engine::cpu::LlamaModel automatic(path,32,1024*1024),serial(path,32,1024*1024);
            automatic.set_threads(2);serial.set_threads(2);serial.set_fused_ffn(false);
            engine::cpu::Trace audit;automatic.set_trace(&audit);std::vector<std::int32_t> ids(n);
            for(std::size_t i=0;i<n;++i)ids[i]=i%8;
            auto actual=automatic.prefill_all_logits(ids),expected=serial.prefill_all_logits(ids);
            check(actual==expected);check((audit.entries[static_cast<std::size_t>(engine::cpu::TraceOp::FfnFused)].calls>0)==(n>=16));
            for(std::size_t layer=0;layer<2;++layer){std::vector<float> ak,av,bk,bv;automatic.copy_kv_cache(layer,ak,av);serial.copy_kv_cache(layer,bk,bv);check(ak==bk && av==bv);}
        }
        make_model(path,32);prompt_lookup_model_test(path);greedy_tree_test(path);
        make_model(path,32,true,4,8,true);prompt_lookup_model_test(path);greedy_tree_test(path);
        // TurboQ4 engine opt-in (planar-inspired 4-bit KV, approximation not parity).
        make_model(path,8,true,4,8);
        engine::cpu::LlamaModel exact(path,8,1024*1024);
        engine::cpu::LlamaModel fast(path,8,1024*1024);
        check(exact.kv_precision() == engine::cpu::KVPrecision::FP32);
        check(fast.kv_precision() == engine::cpu::KVPrecision::FP32);
        auto exact_logits = exact.prefill({1,2,3});
        check(exact_logits.size() == 8);
        const auto exact_storage = exact.kv_storage_bytes();
        fast.set_kv_precision(engine::cpu::KVPrecision::TurboQ4);
        check(fast.kv_precision() == engine::cpu::KVPrecision::TurboQ4);
        check(fast.kv_storage_bytes() == 0ull);
        auto fast_logits = fast.prefill({1,2,3});
        check(fast_logits.size() == 8 && fast.position() == 3);
        for (auto x : fast_logits) check(std::isfinite(x));
        check(fast.kv_storage_bytes() > 0ull && fast.kv_storage_bytes() < exact_storage);
        // Bitwise determinism across identical instances (seeded angles + codebook).
        engine::cpu::LlamaModel fast2(path,8,1024*1024);
        fast2.set_kv_precision(engine::cpu::KVPrecision::TurboQ4);
        auto fast_logits2 = fast2.prefill({1,2,3});
        for (std::size_t i = 0; i < fast_logits.size(); ++i) check(fast_logits2[i] == fast_logits[i]);
        std::vector<float> fk, fv; fast.copy_kv_cache(0, fk, fv);
        check(fk.size() == 3 * 2 && fv.size() == 3 * 2);  // kv_width(2) * 3 positions
        double max_abs = 0;
        for (std::size_t i = 0; i < fast_logits.size(); ++i) max_abs = std::max(max_abs, double(std::abs(fast_logits[i] - exact_logits[i])));
        std::cout << "  [turboq4 engine test] storage: exact=" << exact_storage << " turboq4=" << fast.kv_storage_bytes()
                  << " ratio=" << (exact_storage ? double(fast.kv_storage_bytes()) / double(exact_storage) : 0.0)
                  << " max_abs_logit_delta=" << max_abs << " (approximation, not parity)\n";
        // Single-token decode path (step) with packed KV: logits stay finite and
        // drift stays small vs the exact engine (approximation, not parity).
        { engine::cpu::LlamaModel exact_d(path,8,1024*1024), fast_d(path,8,1024*1024);
          fast_d.set_kv_precision(engine::cpu::KVPrecision::TurboQ4);
          exact_d.prefill({1,2,3});
          fast_d.prefill({1,2,3});
          double decode_max = 0;
          for (int i = 0; i < 3; ++i) {
              auto el = exact_d.decode(1);
              auto fl = fast_d.decode(1);
              check(el.size() == fl.size());
              for (std::size_t k = 0; k < fl.size(); ++k) {
                  check(std::isfinite(fl[k]));
                  decode_max = std::max(decode_max, double(std::abs(el[k] - fl[k])));
              }
              std::cout << "  [turboq4 decode test] step " << (i+1) << " max_abs_delta=" << decode_max << " (approximation, not parity)\n";
          }
          check(decode_max < 0.2);
          for (std::size_t layer = 0; layer < 2; ++layer) { std::vector<float> ek, ev, fk2, fv2; exact_d.copy_kv_cache(layer, ek, ev); fast_d.copy_kv_cache(layer, fk2, fv2); check(ek.size() == fk2.size() && ev.size() == fv2.size()); } }
        // Windowed decode path with packed KV (sinks + window, 4/8 fixture).
        { engine::cpu::LlamaModel exact_w(path,8,1024*1024), fast_w(path,8,1024*1024);
          exact_w.set_windowed_sink_attention(6, 1);
          fast_w.set_windowed_sink_attention(6, 1);
          fast_w.set_kv_precision(engine::cpu::KVPrecision::TurboQ4);
          exact_w.prefill({1,2,3});
          fast_w.prefill({1,2,3});
          double wmax = 0;
          for (int i = 0; i < 2; ++i) {
              auto el = exact_w.decode(1);
              auto fl = fast_w.decode(1);
              for (std::size_t k = 0; k < fl.size(); ++k) {
                  check(std::isfinite(fl[k]));
                  wmax = std::max(wmax, double(std::abs(el[k] - fl[k])));
              }
          }
          std::cout << "  [turboq4 windowed decode test] max_abs_delta=" << wmax << " (approximation, not parity)\n";
          check(wmax < 0.2); }
        // Rollback on error leaves committed KV unchanged.
        bool threw = false;
        try { (void)fast.prefill({8}); } catch (const std::out_of_range&) { threw = true; }
        check(threw && fast.position() == 3);
        // Sequences inherit the precision set at creation.
        fast.create_sequence(42);
        auto seq_logits = fast.prefill_sequence_all_logits(42, {1,2});
        check(seq_logits.size() == 16 && fast.sequence_position(42) == 2);
        std::vector<float> atsk, atsv; fast.copy_sequence_kv(42, 0, atsk, atsv);
        check(atsk.size() == 2 * 2 && atsv.size() == 2 * 2);
        // Precision switches are refused while KV (default or sequence) is committed.
        bool refused = false;
        try { fast.set_kv_precision(engine::cpu::KVPrecision::FP32); } catch (const std::logic_error&) { refused = true; }
        check(refused);
        // Empty default sequence after reset allows a switch; sequence removal included.
        fast.reset();
        fast.remove_sequence(42);
        fast.set_kv_precision(engine::cpu::KVPrecision::FP32);
        check(fast.kv_precision() == engine::cpu::KVPrecision::FP32 && fast.position() == 0 && fast.kv_storage_bytes() == 0ull);
        // ---- Exact prompt-prefix cache (opt-in, off by default) ----
        // Default: disabled; single-token prefills bypass the cache entirely.
        { engine::cpu::LlamaModel def(path, 8, 1024*1024);
          check(!def.prefix_cache_enabled());
          check(def.prefix_cache_entry_count() == 0);
          auto d1 = def.prefill({1,2,3});
          check(d1.size() == 8);
          check(def.prefix_cache_entry_count() == 0);
          auto d2 = def.prefill({4});
          check(d2.size() == 8 && def.position() == 4);
          check(def.prefix_cache_entry_count() == 0);
        }
        // Enabling commits after a successful fresh-sequence prefill.
        { engine::cpu::LlamaModel cached(path, 8, 1024*1024);
          cached.set_prefix_cache();
          check(cached.prefix_cache_enabled());
          auto first = cached.prefill({1,2,3});
          check(cached.position() == 3 && cached.prefix_cache_entry_count() == 1);
          engine::cpu::LlamaModel ref(path, 8, 1024*1024);
          check(first == ref.prefill({1,2,3}));
        }
        // Restore a strict-prefix entry and recompute only the suffix: logits
        // bit-identical to the uncached engine.
        { engine::cpu::LlamaModel cached(path, 8, 1024*1024);
          cached.set_prefix_cache();
          cached.prefill({1,2,3});
          cached.reset();
          auto restored = cached.prefill({1,2,3,4});
          check(cached.prefix_cache_restore_hits() == 1);
          engine::cpu::LlamaModel ref(path, 8, 1024*1024);
          auto ref_logits = ref.prefill({1,2,3,4});
          check(restored == ref_logits);
          check(cached.position() == 4);
          for (std::size_t layer = 0; layer < 2; ++layer) {
              std::vector<float> ak, av, bk, bv;
              cached.copy_kv_cache(layer, ak, av);
              ref.copy_kv_cache(layer, bk, bv);
              check(ak == bk && av == bv);
          }
          check(cached.prefix_cache_entry_count() == 2);  // {1,2,3} + {1,2,3,4}
        }
        // Multi-token suffix after restoring an earlier entry.
        { engine::cpu::LlamaModel cached2(path, 8, 1024*1024);
          cached2.set_prefix_cache();
          cached2.prefill({1,2,3});
          cached2.reset();
          auto restored = cached2.prefill({1,2,3,4,5});
          check(cached2.prefix_cache_restore_hits() == 1);
          engine::cpu::LlamaModel ref(path, 8, 1024*1024);
          auto ref_logits = ref.prefill({1,2,3,4,5});
          check(restored == ref_logits);
          check(cached2.prefix_cache_entry_count() == 2);  // {1,2,3} + {1,2,3,4,5}
        }
        // Restore miss (no prefix match) still commits and stays exact.
        { engine::cpu::LlamaModel cached3(path, 8, 1024*1024);
          cached3.set_prefix_cache();
          cached3.prefill({1,2,3});
          cached3.reset();
          auto miss = cached3.prefill({4,5,6});
          check(cached3.prefix_cache_restore_hits() == 0);
          engine::cpu::LlamaModel ref(path, 8, 1024*1024);
          check(miss == ref.prefill({4,5,6}));
          check(cached3.prefix_cache_entry_count() == 2);  // {1,2,3} + {4,5,6}
        }
        // Strict-shorter prefix is required; an input equal to an entry is not restored.
        { engine::cpu::LlamaModel cached4(path, 8, 1024*1024);
          cached4.set_prefix_cache();
          auto first = cached4.prefill({1,2,3});
          cached4.reset();
          auto again = cached4.prefill({1,2,3});
          check(cached4.prefix_cache_restore_hits() == 0);
          check(again == first);
          check(cached4.prefix_cache_entry_count() == 1);  // equal entry not re-committed
        }
        // LRU bound: 4 entries, oldest evicted on commit.
        { engine::cpu::LlamaModel lru(path, 8, 1024*1024);
          lru.set_prefix_cache();
          auto commit_one = [&](std::vector<std::int32_t> toks) { lru.reset(); lru.prefill(toks); };
          commit_one({1,2}); commit_one({3,4}); commit_one({5,6}); commit_one({7,0});
          check(lru.prefix_cache_entry_count() == 4);
          commit_one({0,1});                                 // {1,2} evicted
          check(lru.prefix_cache_entry_count() == 4);
          lru.reset();
          auto restored = lru.prefill({3,4,5});
          check(lru.prefix_cache_restore_hits() == 1);              // restores {3,4}
          engine::cpu::LlamaModel ref(path, 8, 1024*1024);
          check(restored == ref.prefill({3,4,5}));
        }
        // reset() does NOT clear the cache; a precision switch does (and is
        // refused while KV is committed).
        { engine::cpu::LlamaModel clear_test(path, 8, 1024*1024);
          clear_test.set_prefix_cache();
          clear_test.prefill({1,2,3});
          check(clear_test.prefix_cache_entry_count() == 1);
          bool refused = false;
          try { clear_test.set_kv_precision(engine::cpu::KVPrecision::TurboQ4); } catch (const std::logic_error&) { refused = true; }
          check(refused);
          clear_test.reset();
          check(clear_test.prefix_cache_entry_count() == 1);
          clear_test.set_kv_precision(engine::cpu::KVPrecision::TurboQ4);
          check(clear_test.prefix_cache_entry_count() == 0);
          clear_test.set_kv_precision(engine::cpu::KVPrecision::FP32);
          check(clear_test.kv_precision() == engine::cpu::KVPrecision::FP32);
        }
        // The all-logits path never restores: logits for every position.
        { engine::cpu::LlamaModel cached5(path, 8, 1024*1024);
          cached5.set_prefix_cache();
          cached5.prefill({1,2,3});
          cached5.reset();
          auto all = cached5.prefill_all_logits({1,2,3,4});
          check(cached5.prefix_cache_restore_hits() == 0);
          check(all.size() == 4 * 8);
          engine::cpu::LlamaModel ref(path, 8, 1024*1024);
          check(all == ref.prefill_all_logits({1,2,3,4}));
        }
        // Oversized snapshots are kept alone (>1 GiB). Not exercised here — the
        // synthetic fixture never approaches that size.
        // ---- end of prefix-cache test block ----

        std::remove(path.c_str()); std::cout<<"Llama and restricted MoE model tests passed\n";return 0;
    } catch(const std::exception& e) {std::remove(path.c_str());std::cerr<<e.what()<<'\n';return 1;}
}

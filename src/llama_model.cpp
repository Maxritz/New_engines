#include "engine/llama_model.h"
#include "engine/gguf.h"
#include "engine/ops.h"
#include "engine/tensor.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace engine::cpu {
namespace {
const gguf::Metadata* find_meta(const gguf::Model& m,const std::string& key) {
    for(const auto& v:m.metadata) if(v.key==key) return &v;
    return nullptr;
}
std::size_t u32(const gguf::Model& m,const std::string& key,std::size_t fallback=0) {
    auto* p=find_meta(m,key); if(!p) return fallback;
    if(p->type!=4) throw std::runtime_error("expected uint32: "+key);
    return std::get<std::uint64_t>(p->typed_value);
}
float real(const gguf::Model& m,const std::string& key,float fallback) {
    auto* p=find_meta(m,key); if(!p) return fallback;
    if(p->type!=6) throw std::runtime_error("expected float32: "+key);
    auto v=std::get<float>(p->typed_value); if(!std::isfinite(v)) throw std::runtime_error("non-finite: "+key); return v;
}
const gguf::Tensor& tensor(const gguf::Model& model,const std::string& name) {
    for(const auto& t:model.tensors) if(t.name==name) return t;
    throw std::runtime_error("missing tensor: "+name);
}
// Compute one position's angles once, then reuse them for every layer and head.
void prepare_rope(float* angles,std::size_t dim,std::size_t pos,float base) {
    for(std::size_t i=0;i<dim;i+=2) {
        const double theta=double(pos)*std::pow(double(base),-double(i)/double(dim));
        angles[i]=float(std::cos(theta)); angles[i+1]=float(std::sin(theta));
    }
}
void apply_rope(float* x,const float* angles,std::size_t dim) {
    for(std::size_t i=0;i<dim;i+=2) {
        const float a=x[i],b=x[i+1],c=angles[i],s=angles[i+1];
        x[i]=a*c-b*s; x[i+1]=a*s+b*c;
    }
}
struct Layer {
    std::vector<float> anorm,fnorm;
    Matrix q,k,v,o,gate,up,down;
    KVCache cache;
    Layer(std::vector<float> a,std::vector<float> f,Matrix q_,Matrix k_,Matrix v_,Matrix o_,Matrix gate_,Matrix up_,Matrix down_,std::size_t kv_width,std::size_t context)
      : anorm(std::move(a)),fnorm(std::move(f)),q(std::move(q_)),k(std::move(k_)),v(std::move(v_)),o(std::move(o_)),gate(std::move(gate_)),up(std::move(up_)),down(std::move(down_)),cache(kv_width,context) {}
};
}
struct LlamaModel::Impl {
    std::size_t width,hidden,heads,kv_heads,head_dim,kv_width,context,vocab,pos=0;
    float epsilon,rope_base;
    Trace* trace=nullptr;
    TensorObserver observer=nullptr; void* observer_user=nullptr; bool observe_all_prefill=false;
    void observe(const char* name,std::size_t layer,const float* data,std::size_t count) const {
        if(observer)observer(observer_user,name,layer,data,count);
    }
    std::unique_ptr<ThreadPool> pool;
    std::size_t pool_spin=0;
    bool fused_ffn=false;
    bool prefill_f16c=false;
    bool decode_f16c=false;
    bool short_prefill_parallel=false;
    bool decode_iq4_rows2=false;
    bool fused_qkv=false;
    bool decode_ffn_parallel=false;
    bool decode_ffn_tile_activation=false;
    bool q8_activations=false;
    bool ggml_q8_activations=false;
    bool ggml_q8_head=true;
    PrefillAttention prefill_attention=PrefillAttention::Strided;
    std::unique_ptr<Matrix> embedding,output;
    std::vector<float> output_norm;
    std::vector<Layer> layers;
    // Reused per-instance buffers. A model is single-submitter/non-reentrant.
    struct Scratch {std::vector<float> x,norm,q,k,v,attn,proj,gate,up,down;std::vector<double> scores;} scratch;
    std::vector<float> rope_cache;
    const float* rope_for(std::size_t begin,std::size_t count) {
        if(begin>context || count>context-begin || begin+count>std::numeric_limits<std::size_t>::max()/head_dim)
            throw std::overflow_error("RoPE cache dimensions overflow");
        const auto end=begin+count, old=rope_cache.size()/head_dim;
        if(end>old){rope_cache.resize(end*head_dim);for(std::size_t p=old;p<end;++p)prepare_rope(rope_cache.data()+p*head_dim,head_dim,p,rope_base);}
        return rope_cache.data()+begin*head_dim;
    }
    Impl(const std::string& path,std::size_t ctx,std::uint64_t limit) {
        const auto m=gguf::inspect(path);
        const auto* arch=find_meta(m,"general.architecture");
        if(!arch || arch->type!=8 || arch->value!="llama") throw std::runtime_error("only dense llama architecture is supported");
        width=u32(m,"llama.embedding_length"); hidden=u32(m,"llama.feed_forward_length"); heads=u32(m,"llama.attention.head_count");
        kv_heads=u32(m,"llama.attention.head_count_kv",heads); const auto count=u32(m,"llama.block_count");
        const auto train_ctx=u32(m,"llama.context_length");
        if(!width || !hidden || !heads || !kv_heads || heads%kv_heads || width%heads || !count || count>1024 || !ctx || !train_ctx || ctx>train_ctx)
            throw std::runtime_error("invalid Llama dimensions or context");
        head_dim=width/heads;
        if(head_dim%2 || u32(m,"llama.rope.dimension_count",head_dim)!=head_dim) throw std::runtime_error("only full even-dimensional RoPE is supported");
        if(u32(m,"llama.expert_count",0) || find_meta(m,"llama.rope.scaling.type") || find_meta(m,"llama.attention.layer_norm_epsilon") || find_meta(m,"llama.attention.scale"))
            throw std::runtime_error("unsupported MoE, RoPE scaling, attention scaling or norm variant");
        epsilon=real(m,"llama.attention.layer_norm_rms_epsilon",0); rope_base=real(m,"llama.rope.freq_base",10000);
        if(!(epsilon>0) || !(rope_base>0)) throw std::runtime_error("invalid Llama norm or RoPE parameters");
        kv_width=head_dim*kv_heads; context=ctx;
        const auto& emb=tensor(m,"token_embd.weight");
        if(emb.dimensions.size()!=2 || emb.dimensions[0]!=width || !emb.dimensions[1] || emb.dimensions[1]>std::numeric_limits<std::int32_t>::max()) throw std::runtime_error("invalid embedding shape");
        vocab=emb.dimensions[1];
        std::unordered_set<std::string> used;
        std::uint64_t total=0;
        auto read=[&](const std::string& name,const std::vector<std::uint64_t>& shape) {
            const auto& desc=tensor(m,name);
            if(desc.dimensions!=shape || !desc.byte_size) throw std::runtime_error("invalid tensor shape/type: "+name);
            if(desc.byte_size>limit-total) throw std::runtime_error("weight allocation limit exceeded");
            total+=desc.byte_size; used.insert(name);
            return gguf::read_tensor(path,name,desc.byte_size);
        };
        auto matrix=[&](const std::string& name,std::size_t cols,std::size_t rows) { return Matrix(read(name,{cols,rows})); };
        auto norm=[&](const std::string& name) {
            auto data=read(name,{width});
            if(data.descriptor.type!=0 && data.descriptor.type!=1) throw std::runtime_error("unsupported norm type: "+name);
            data.descriptor.dimensions.push_back(1); Matrix mat(std::move(data)); std::vector<float> v(width); mat.row(0,v.data()); return v;
        };
        embedding=std::make_unique<Matrix>(matrix("token_embd.weight",width,vocab));
        output_norm=norm("output_norm.weight");
        bool has_output=false; for(const auto& t:m.tensors) if(t.name=="output.weight") has_output=true;
        if(has_output) output=std::make_unique<Matrix>(matrix("output.weight",width,vocab));
        layers.reserve(count);
        for(std::size_t i=0;i<count;++i) {
            const auto prefix="blk."+std::to_string(i)+".";
            auto a=norm(prefix+"attn_norm.weight"), f=norm(prefix+"ffn_norm.weight");
            auto q=matrix(prefix+"attn_q.weight",width,width), k=matrix(prefix+"attn_k.weight",width,kv_width), v=matrix(prefix+"attn_v.weight",width,kv_width);
            auto o=matrix(prefix+"attn_output.weight",width,width), gate=matrix(prefix+"ffn_gate.weight",width,hidden), up=matrix(prefix+"ffn_up.weight",width,hidden), down=matrix(prefix+"ffn_down.weight",hidden,width);
            layers.emplace_back(std::move(a),std::move(f),std::move(q),std::move(k),std::move(v),std::move(o),std::move(gate),std::move(up),std::move(down),kv_width,context);
        }
        for(const auto& t:m.tensors) if(!used.count(t.name)) throw std::runtime_error("unsupported extra tensor: "+t.name);
    }
    struct Packed {
        std::vector<Q8ActivationBlock> ordinary,k,affine;
        bool ggml=false;
        const Q8ActivationBlock* for_matrix(const Matrix& m) const {
            if(!m.supports_q8_activations())return nullptr;
            if(ggml && m.type()==7)return affine.empty()?nullptr:affine.data();
            if(ggml && m.type()==12)return k.empty()?nullptr:k.data();
            return ordinary.empty()?nullptr:ordinary.data();
        }
    };
    unsigned pack_need(const Matrix& m) const {
        if(!m.supports_q8_activations())return 0;
        if(ggml_q8_activations && m.type()==7)return 4u;
        return ggml_q8_activations && m.type()==12?2u:1u;
    }
    Packed pack_if(unsigned wanted,const float* input,std::size_t n,std::size_t cols) {
        Packed p;p.ggml=ggml_q8_activations;
        if(!q8_activations || !wanted || cols%32)return p;
        TraceScope scope(trace,TraceOp::ActivationPack);
        if(ggml_q8_activations){if(wanted&1)p.ordinary=pack_ggml_q8_activations(input,n,cols,false);if((wanted&2) && cols%256==0)p.k=pack_ggml_q8_activations(input,n,cols,true);if(wanted&4)p.affine=pack_ggml_q8_1_activations(input,n,cols);}
        else p.ordinary=pack_q8_activations(input,n,cols);
        return p;
    }
    void project(const Matrix& matrix,const float* input,float* output,const Packed* p=nullptr) {
        const auto* packed=p?p->for_matrix(matrix):nullptr;
        if(packed) {
            if(pool && pool->size()>1 && matrix.rows()>=1024)pool->run(matrix.rows(),[&](std::size_t a,std::size_t b){matrix.multiply_q8_rows(packed,output+a,1,a,b-a);});
            else matrix.multiply_q8(packed,output,1);
        }
        else if(pool && pool->size()>1 && matrix.rows()>=1024) {
            pool->run(matrix.rows(),[&](std::size_t a,std::size_t b){matrix.multiply_rows(input,output+a,a,b-a,decode_f16c);});
        } else matrix.multiply_rows(input,output,0,matrix.rows(),decode_f16c);
    }
    void project_batch(const Matrix& matrix,const float* input,float* output,std::size_t n,const Packed* p=nullptr) {
        const auto* packed=p?p->for_matrix(matrix):nullptr;
        const auto tiles=n/4+(n%4!=0);
        auto work=[&](std::size_t start,std::size_t count) {
            if(packed && matrix.supports_q8_activations()) matrix.multiply_q8(packed+start*(matrix.cols()/32),output+start*matrix.rows(),count);
            else if(q8_activations) for(std::size_t i=0;i<count;++i) matrix.multiply(input+(start+i)*matrix.cols(),output+(start+i)*matrix.rows());
            else matrix.multiply_batch(input+start*matrix.cols(),output+start*matrix.rows(),count,false,prefill_f16c && !q8_activations);
        };
        if(pool && pool->size()>1 && tiles>=pool->size() && n>=8) {
            pool->run(tiles,[&](std::size_t a,std::size_t b){const auto start=a*4,end=std::min(n,b*4);work(start,end-start);});
        } else work(0,n);
    }
    void project_ffn_fused(const Layer& layer,const float* input,float* gate,float* up,std::size_t n,const Packed* p=nullptr,float* observed_gate=nullptr) {
        const auto* pg=p?p->for_matrix(layer.gate):nullptr;
        const auto* pu=p?p->for_matrix(layer.up):nullptr;
        const auto tiles=n/8+(n%8!=0);
        auto work=[&](std::size_t a,std::size_t b) {
            for(auto tile=a;tile<b;++tile) {
                const auto start=tile*8,count=std::min<std::size_t>(8,n-start);
                if(pg)layer.gate.multiply_q8(pg+start*(width/32),gate+start*hidden,count);
                else layer.gate.multiply_batch(input+start*width,gate+start*hidden,count,false,prefill_f16c && !q8_activations);
                if(pu)layer.up.multiply_q8(pu+start*(width/32),up+start*hidden,count);
                else layer.up.multiply_batch(input+start*width,up+start*hidden,count,false,prefill_f16c && !q8_activations);
                if(observed_gate)std::copy_n(gate+start*hidden,count*hidden,observed_gate+start*hidden);
                silu_multiply(gate+start*hidden,up+start*hidden,gate+start*hidden,count*hidden);
            }
        };
        if(short_prefill_parallel && pool && pool->size()==2 && n==8) {
            pool->run(2,[&](std::size_t a,std::size_t b){for(auto job=a;job<b;++job) {
                const auto& m=job==0?layer.gate:layer.up; float* dst=job==0?gate:up;
                const auto* packed=job==0?pg:pu;
                if(packed)m.multiply_q8(packed,dst,n);
                else m.multiply_batch(input,dst,n,false,prefill_f16c && !q8_activations);
            }});
            if(observed_gate)std::copy_n(gate,n*hidden,observed_gate);
            silu_multiply(gate,up,gate,n*hidden);
        } else if(pool && pool->size()>1 && tiles>=pool->size() && n>=16)pool->run(tiles,work);else work(0,tiles);
    }
    void observe_prefill(const char* name,std::size_t layer,const float* data,std::size_t width,std::size_t n) const {
        if(observer) observe(name,layer,observe_all_prefill?data:data+(n-1)*width,observe_all_prefill?n*width:width);
    }
    // Layer-major prefill makes independent token projections available as a batch;
    // attention still executes causally against the existing per-layer KV cache.
    std::vector<float> prefill_batch(const std::vector<std::int32_t>& tokens,bool want_logits) {
        const auto n=tokens.size(), start=pos;
        if(n>std::numeric_limits<std::size_t>::max()/std::max({width,hidden,kv_width}))
            throw std::overflow_error("prefill scratch dimensions overflow");
        auto& [x,norm,q,k,v,attn,proj,gate,up,down,scores]=scratch;
        { TraceScope scope(trace,TraceOp::Scratch);
          x.resize(n*width);norm.resize(n*width);q.resize(n*width);k.resize(n*kv_width);v.resize(n*kv_width);
          attn.resize(n*width);proj.resize(n*width);gate.resize(n*hidden);up.resize(n*hidden);down.resize(n*width); }
        if(head_dim>(std::numeric_limits<std::size_t>::max()-40)/4 || start+n>std::numeric_limits<std::size_t>::max()-head_dim)
            throw std::overflow_error("attention scratch overflow");
        std::vector<float> logits;
        { TraceScope scope(trace,TraceOp::Scratch); scores.resize(prefill_attention==PrefillAttention::TiledOnline ? 4*(head_dim+2)+32 : start+n+head_dim); logits.resize(want_logits?vocab:0); }
        const float* angles;
        { TraceScope scope(trace,TraceOp::Rope); angles=rope_for(start,n); }
        try {
            { TraceScope scope(trace,TraceOp::Embed); for(std::size_t t=0;t<n;++t) embedding->row(tokens[t],x.data()+t*width); }
            for(std::size_t li=0;li<layers.size();++li) { auto& l=layers[li];
                { TraceScope scope(trace,TraceOp::Norm); for(std::size_t t=0;t<n;++t) rms_norm(x.data()+t*width,l.anorm.data(),norm.data()+t*width,width,epsilon); }
                observe_prefill("attn_norm",li,norm.data(),width,n);
                auto norm_q8=pack_if(pack_need(l.q) | pack_need(l.k) | pack_need(l.v),norm.data(),n,width);
                const auto* aq=&norm_q8;
                if(short_prefill_parallel && fused_qkv && pool && pool->size()==2 && n==8) {
                    TraceScope scope(trace,TraceOp::QkvFused,(l.q.byte_size()+l.k.byte_size()+l.v.byte_size())*n);
                    auto work=[&](const Matrix& m,float* dst){
                        const auto* packed=aq->for_matrix(m);
                        if(packed)m.multiply_q8(packed,dst,n);
                        else if(q8_activations)for(std::size_t j=0;j<n;++j)m.multiply(norm.data()+j*width,dst+j*m.rows());
                        else m.multiply_batch(norm.data(),dst,n,false,prefill_f16c);
                    };
                    pool->run(2,[&](std::size_t a,std::size_t b){for(auto job=a;job<b;++job){if(job==0){work(l.q,q.data());work(l.k,k.data());}else work(l.v,v.data());}});
                } else if(fused_qkv && pool && pool->size()>1 && n>=8 && (n/8+(n%8!=0))>=pool->size()) {
                    TraceScope scope(trace,TraceOp::QkvFused,(l.q.byte_size()+l.k.byte_size()+l.v.byte_size())*n);
                    const auto tiles=n/8+(n%8!=0);
                    pool->run(tiles,[&](std::size_t a,std::size_t b){for(std::size_t tile=a;tile<b;++tile){
                        const auto start=tile*8,count=std::min<std::size_t>(8,n-start);
                        auto work=[&](const Matrix& m,float* dst){
                            const auto* packed=aq->for_matrix(m);
                            if(packed)m.multiply_q8(packed+start*(width/32),dst+start*m.rows(),count);
                            else if(q8_activations)for(std::size_t j=0;j<count;++j)m.multiply(norm.data()+(start+j)*width,dst+(start+j)*m.rows());
                            else m.multiply_batch(norm.data()+start*width,dst+start*m.rows(),count,false,prefill_f16c && !q8_activations);
                        };work(l.q,q.data());work(l.k,k.data());work(l.v,v.data());
                    }});
                } else {
                    { TraceScope scope(trace,TraceOp::Query,l.q.byte_size()*n); project_batch(l.q,norm.data(),q.data(),n,aq); }
                    { TraceScope scope(trace,TraceOp::Key,l.k.byte_size()*n); project_batch(l.k,norm.data(),k.data(),n,aq); }
                    { TraceScope scope(trace,TraceOp::Value,l.v.byte_size()*n); project_batch(l.v,norm.data(),v.data(),n,aq); }
                }
                { TraceScope scope(trace,TraceOp::Attention);
                  for(std::size_t t=0;t<n;++t) {
                    auto* qt=q.data()+t*width; auto* kt=k.data()+t*kv_width;
                    for(std::size_t h=0;h<heads;++h) apply_rope(qt+h*head_dim,angles+t*head_dim,head_dim);
                    for(std::size_t h=0;h<kv_heads;++h) apply_rope(kt+h*head_dim,angles+t*head_dim,head_dim);
                    if(!l.cache.append(kt,v.data()+t*kv_width)) throw std::runtime_error("KV cache append failed");
                  }
                  observe_prefill("Qcur",li,q.data(),width,n);
                  observe_prefill("Kcur",li,k.data(),kv_width,n);
                  observe_prefill("Vcur",li,v.data(),kv_width,n);
                  for(std::size_t h=0;h<heads;++h) {
                    const auto kh=h/(heads/kv_heads);
                    if(prefill_attention==PrefillAttention::TiledOnline) {
                        if(!attention_tiled_causal(q.data()+h*head_dim,l.cache.keys()+kh*head_dim,l.cache.values()+kh*head_dim,
                            attn.data()+h*head_dim,scores.data(),n,start,head_dim,width,kv_width)) throw std::runtime_error("invalid tiled attention");
                    } else for(std::size_t t=0;t<n;++t) {
                        if(!attention_strided(q.data()+t*width+h*head_dim,l.cache.keys()+kh*head_dim,l.cache.values()+kh*head_dim,
                            attn.data()+t*width+h*head_dim,scores.data(),start+t+1,head_dim,kv_width)) throw std::runtime_error("invalid attention");
                    }
                  }
                }
                auto out_q8=pack_if(pack_need(l.o),attn.data(),n,width);
                { TraceScope scope(trace,TraceOp::AttnOut,l.o.byte_size()*n); project_batch(l.o,attn.data(),proj.data(),n,&out_q8); }
                observe_prefill("attn_out",li,proj.data(),width,n);
                for(std::size_t i=0;i<n*width;++i)x[i]+=proj[i];
                observe_prefill("ffn_inp",li,x.data(),width,n);
                { TraceScope scope(trace,TraceOp::Norm); for(std::size_t t=0;t<n;++t) rms_norm(x.data()+t*width,l.fnorm.data(),norm.data()+t*width,width,epsilon); }
                observe_prefill("ffn_norm",li,norm.data(),width,n);
                auto ffn_q8=pack_if(pack_need(l.gate) | pack_need(l.up),norm.data(),n,width);
                const auto* fq=&ffn_q8;
                if(fused_ffn) {
                    TraceScope scope(trace,TraceOp::FfnFused,(l.gate.byte_size()+l.up.byte_size())*n);
                    std::vector<float> observed_gate;if(observer)observed_gate.resize(n*hidden);
                    project_ffn_fused(l,norm.data(),gate.data(),up.data(),n,fq,observer?observed_gate.data():nullptr);
                    if(observer){observe_prefill("ffn_gate",li,observed_gate.data(),hidden,n);observe_prefill("ffn_up",li,up.data(),hidden,n);}
                } else {
                    { TraceScope scope(trace,TraceOp::Gate,l.gate.byte_size()*n); project_batch(l.gate,norm.data(),gate.data(),n,fq); }
                    { TraceScope scope(trace,TraceOp::Up,l.up.byte_size()*n); project_batch(l.up,norm.data(),up.data(),n,fq); }
                    observe_prefill("ffn_gate",li,gate.data(),hidden,n);
                    observe_prefill("ffn_up",li,up.data(),hidden,n);
                    silu_multiply(gate.data(),up.data(),gate.data(),n*hidden);
                }
                observe_prefill("ffn_swiglu",li,gate.data(),hidden,n);
                auto down_q8=pack_if(pack_need(l.down),gate.data(),n,hidden);
                { TraceScope scope(trace,TraceOp::Down,l.down.byte_size()*n); project_batch(l.down,gate.data(),down.data(),n,&down_q8); }
                observe_prefill("ffn_down",li,down.data(),width,n);
                for(std::size_t i=0;i<n*width;++i)x[i]+=down[i];
                observe_prefill("l_out",li,x.data(),width,n);
            }
            if(want_logits) {
                { TraceScope scope(trace,TraceOp::Norm); rms_norm(x.data()+(n-1)*width,output_norm.data(),norm.data(),width,epsilon); }
                observe("result_norm",std::size_t(-1),norm.data(),width);
                {const auto& head=(output?*output:*embedding);auto hq=pack_if(ggml_q8_activations && !ggml_q8_head?0:pack_need(head),norm.data(),1,width); TraceScope scope(trace,TraceOp::Head,head.byte_size());project(head,norm.data(),logits.data(),&hq);}
                observe("result_output",std::size_t(-1),logits.data(),logits.size());
                for(auto val:logits)if(!std::isfinite(val))throw std::runtime_error("non-finite logits");
            }
        } catch(...) { for(auto& l:layers) if(l.cache.size()>start) l.cache.rewind(start); throw; }
        pos+=n; return logits;
    }
    std::vector<float> step(std::int32_t token,bool want_logits=true) {
        if(token<0 || std::size_t(token)>=vocab || pos>=context) throw std::out_of_range("token or context out of range");
        auto& [x,norm,q,k,v,attn,proj,gate,up,down,scores]=scratch;
        std::vector<float> logits;
        { TraceScope scope(trace,TraceOp::Scratch); x.resize(width);norm.resize(width);q.resize(width);k.resize(kv_width);v.resize(kv_width);attn.resize(width);proj.resize(width);gate.resize(hidden);up.resize(hidden);down.resize(width);if(want_logits) logits.resize(vocab); }
        if(pos+1>std::numeric_limits<std::size_t>::max()-head_dim) throw std::overflow_error("attention scratch overflow");
        { TraceScope scope(trace,TraceOp::Scratch); scores.resize(pos+1+head_dim); }
        const float* angles;
        { TraceScope scope(trace,TraceOp::Rope); angles=rope_for(pos,1); }
        { TraceScope scope(trace,TraceOp::Embed); embedding->row(token,x.data()); }
        try {
            for(std::size_t li=0;li<layers.size();++li) { auto& l=layers[li];
                { TraceScope scope(trace,TraceOp::Norm); rms_norm(x.data(),l.anorm.data(),norm.data(),width,epsilon); }
                observe("attn_norm",li,norm.data(),width);
                auto norm_q8=pack_if(pack_need(l.q) | pack_need(l.k) | pack_need(l.v),norm.data(),1,width);
                const auto* aq=&norm_q8;
                { TraceScope scope(trace,TraceOp::Query,l.q.byte_size()); project(l.q,norm.data(),q.data(),aq); }
                { TraceScope scope(trace,TraceOp::Key,l.k.byte_size()); project(l.k,norm.data(),k.data(),aq); }
                { TraceScope scope(trace,TraceOp::Value,l.v.byte_size()); project(l.v,norm.data(),v.data(),aq); }
                for(std::size_t h=0;h<heads;++h) apply_rope(q.data()+h*head_dim,angles,head_dim);
                for(std::size_t h=0;h<kv_heads;++h) apply_rope(k.data()+h*head_dim,angles,head_dim);
                observe("Qcur",li,q.data(),width);observe("Kcur",li,k.data(),kv_width);observe("Vcur",li,v.data(),kv_width);
                if(!l.cache.append(k.data(),v.data())) throw std::runtime_error("KV cache append failed");
                { TraceScope scope(trace,TraceOp::Attention);
                for(std::size_t h=0;h<heads;++h) {
                    auto kh=h/(heads/kv_heads);
                    if(!attention_strided(q.data()+h*head_dim,l.cache.keys()+kh*head_dim,l.cache.values()+kh*head_dim,
                        attn.data()+h*head_dim,scores.data(),pos+1,head_dim,kv_width)) throw std::runtime_error("invalid attention");
                }
                }
                auto out_q8=pack_if(pack_need(l.o),attn.data(),1,width);
                { TraceScope scope(trace,TraceOp::AttnOut,l.o.byte_size()); project(l.o,attn.data(),proj.data(),&out_q8); }
                observe("attn_out",li,proj.data(),width);
                for(std::size_t i=0;i<width;++i) x[i]+=proj[i];
                observe("ffn_inp",li,x.data(),width);
                { TraceScope scope(trace,TraceOp::Norm); rms_norm(x.data(),l.fnorm.data(),norm.data(),width,epsilon); }
                observe("ffn_norm",li,norm.data(),width);
                auto ffn_q8=pack_if(pack_need(l.gate) | pack_need(l.up),norm.data(),1,width);
                const auto* fq=&ffn_q8;
                if(decode_ffn_parallel && pool && pool->size()>1 && hidden<=std::numeric_limits<std::size_t>::max()/2) {
                    TraceScope scope(trace,TraceOp::FfnFused,l.gate.byte_size()+l.up.byte_size());
                    auto part=[&](const Matrix& m,float* dst,std::size_t first,std::size_t end){if(first==end)return;
                        const auto* packed=fq->for_matrix(m);
                        if(packed)m.multiply_q8_rows(packed,dst+first,1,first,end-first);
                        else if(decode_iq4_rows2)m.multiply_rows_iq4_rows2(norm.data(),dst+first,first,end-first,decode_f16c);
                        else m.multiply_rows(norm.data(),dst+first,first,end-first,decode_f16c);
                    };
                    if(decode_ffn_tile_activation) {
                        std::vector<float> observed_gate;if(observer)observed_gate.resize(hidden);
                        pool->run(hidden,[&](std::size_t a,std::size_t b){
                            part(l.gate,gate.data(),a,b);part(l.up,up.data(),a,b);
                            if(observer)std::copy_n(gate.data()+a,b-a,observed_gate.data()+a);
                            silu_multiply(gate.data()+a,up.data()+a,gate.data()+a,b-a);
                        });
                        if(observer){observe("ffn_gate",li,observed_gate.data(),hidden);observe("ffn_up",li,up.data(),hidden);}
                    } else {
                        pool->run(hidden*2,[&](std::size_t a,std::size_t b){
                            if(a<hidden)part(l.gate,gate.data(),a,std::min(b,hidden));
                            if(b>hidden)part(l.up,up.data(),a>hidden?a-hidden:0,b-hidden);
                        });
                        observe("ffn_gate",li,gate.data(),hidden);observe("ffn_up",li,up.data(),hidden);
                        silu_multiply(gate.data(),up.data(),gate.data(),hidden);
                    }
                } else {
                    { TraceScope scope(trace,TraceOp::Gate,l.gate.byte_size());
                      if(decode_iq4_rows2 && !fq->for_matrix(l.gate) && (!pool || pool->size()==1))l.gate.multiply_rows_iq4_rows2(norm.data(),gate.data(),0,hidden,decode_f16c);
                      else project(l.gate,norm.data(),gate.data(),fq); }
                    { TraceScope scope(trace,TraceOp::Up,l.up.byte_size());
                      if(decode_iq4_rows2 && !fq->for_matrix(l.up) && (!pool || pool->size()==1))l.up.multiply_rows_iq4_rows2(norm.data(),up.data(),0,hidden,decode_f16c);
                      else project(l.up,norm.data(),up.data(),fq); }
                    observe("ffn_gate",li,gate.data(),hidden);observe("ffn_up",li,up.data(),hidden);
                    silu_multiply(gate.data(),up.data(),gate.data(),hidden);
                }
                observe("ffn_swiglu",li,gate.data(),hidden);
                auto down_q8=pack_if(pack_need(l.down),gate.data(),1,hidden);
                { TraceScope scope(trace,TraceOp::Down,l.down.byte_size()); project(l.down,gate.data(),down.data(),&down_q8); }
                observe("ffn_down",li,down.data(),width);
                for(std::size_t i=0;i<width;++i) x[i]+=down[i];
                observe("l_out",li,x.data(),width);
            }
            if(want_logits) {
                { TraceScope scope(trace,TraceOp::Norm); rms_norm(x.data(),output_norm.data(),norm.data(),width,epsilon); }
                observe("result_norm",std::size_t(-1),norm.data(),width);
                { const auto& head=(output?*output:*embedding); auto hq=pack_if(ggml_q8_activations && !ggml_q8_head?0:pack_need(head),norm.data(),1,width); TraceScope scope(trace,TraceOp::Head,head.byte_size()); project(head,norm.data(),logits.data(),&hq); }
                observe("result_output",std::size_t(-1),logits.data(),logits.size());
                for(auto v_:logits) if(!std::isfinite(v_)) throw std::runtime_error("non-finite logits");
            }
        } catch(...) { for(auto& l:layers) if(l.cache.size()>pos) l.cache.rewind(pos); throw; }
        ++pos; return logits;
    }
};
LlamaModel::LlamaModel(const std::string& path,std::size_t context,std::uint64_t limit):impl_(std::make_unique<Impl>(path,context,limit)) {}
LlamaModel::~LlamaModel()=default;
LlamaModel::LlamaModel(LlamaModel&&) noexcept=default;
LlamaModel& LlamaModel::operator=(LlamaModel&&) noexcept=default;
std::vector<float> LlamaModel::decode(std::int32_t token) { return impl_->step(token); }
std::vector<float> LlamaModel::prefill(const std::vector<std::int32_t>& tokens) { return prefill(tokens,true); }
std::vector<float> LlamaModel::prefill(const std::vector<std::int32_t>& tokens,bool want_logits) {
    if(tokens.empty() || tokens.size()>impl_->context-impl_->pos) throw std::invalid_argument("invalid prefill length");
    for(auto token:tokens) if(token<0 || std::size_t(token)>=impl_->vocab) throw std::out_of_range("token out of range");
    if(tokens.size()==1) return impl_->step(tokens[0],want_logits);
    return impl_->prefill_batch(tokens,want_logits);
}
void LlamaModel::set_tensor_observer(TensorObserver observer,void* user) { impl_->observer=observer;impl_->observer_user=user; }
void LlamaModel::set_observe_all_prefill_tokens(bool enabled) { impl_->observe_all_prefill=enabled; }
void LlamaModel::copy_kv_cache(std::size_t layer,std::vector<float>& keys,std::vector<float>& values) const {
    if(&keys==&values)throw std::invalid_argument("KV output vectors must be distinct");
    if(layer>=impl_->layers.size())throw std::out_of_range("invalid KV layer");
    const auto& cache=impl_->layers[layer].cache;
    const auto count=cache.size()*impl_->kv_width;
    keys.assign(cache.keys(),cache.keys()+count); values.assign(cache.values(),cache.values()+count);
}
void LlamaModel::set_trace(Trace* trace) { impl_->trace=trace; if(impl_->pool) impl_->pool->set_trace(trace); }
void LlamaModel::set_threads(std::size_t threads) { if(!threads || threads>64)throw std::invalid_argument("invalid thread count");
    if(threads==1)impl_->pool.reset();else { impl_->pool=std::make_unique<ThreadPool>(threads,impl_->pool_spin); impl_->pool->set_trace(impl_->trace); } }
void LlamaModel::set_pool_spin_iterations(std::size_t iterations) {
    if(iterations>1000000)throw std::invalid_argument("spin count exceeds limit");
    if(impl_->pool){auto replacement=std::make_unique<ThreadPool>(impl_->pool->size(),iterations);replacement->set_trace(impl_->trace);impl_->pool=std::move(replacement);}
    impl_->pool_spin=iterations;
}
std::size_t LlamaModel::threads() const { return impl_->pool?impl_->pool->size():1; }
void LlamaModel::set_decode_iq4_rows2(bool enabled) { impl_->decode_iq4_rows2=enabled; }
void LlamaModel::set_short_prefill_parallel(bool enabled) { impl_->short_prefill_parallel=enabled; }
void LlamaModel::set_decode_f16c(bool enabled) { impl_->decode_f16c=enabled; }
void LlamaModel::set_prefill_f16c(bool enabled) { impl_->prefill_f16c=enabled; }
void LlamaModel::set_fused_ffn(bool enabled) { impl_->fused_ffn=enabled; }
void LlamaModel::set_fused_qkv(bool enabled) { impl_->fused_qkv=enabled; }
void LlamaModel::set_decode_ffn_parallel(bool enabled) { impl_->decode_ffn_parallel=enabled; }
void LlamaModel::set_decode_ffn_tile_activation(bool enabled) { impl_->decode_ffn_tile_activation=enabled; }
bool LlamaModel::set_packed_q8_head(bool enabled) {
    auto& head=(impl_->output?*impl_->output:*impl_->embedding);
    if(!enabled){head.clear_q8_fp32_rows8();return true;}
    return head.prepare_q8_fp32_rows8();
}
void LlamaModel::set_q4k_scale_cache(bool enabled) { for(auto& l:impl_->layers)l.down.set_q4k_scale_cache(enabled); }
bool LlamaModel::set_integer_q5_attention(bool enabled) {
    auto clear=[&]{for(auto& l:impl_->layers)for(Matrix* m:{&l.v,&l.o})if(m->type()==6)m->clear_q8_integer_rows8();};
    if(!enabled){clear();return true;}
    bool any=false;
    try {for(auto& l:impl_->layers)for(Matrix* m:{&l.v,&l.o})if(m->type()==6){if(!m->prepare_q8_integer_rows8()){clear();return false;}any=true;}}
    catch(...){clear();throw;}
    return any;
}
std::size_t LlamaModel::integer_q5_attention_bytes() const {
    std::size_t bytes=0;for(const auto& l:impl_->layers)for(const Matrix* m:{&l.v,&l.o})if(m->type()==6)bytes+=m->q8_integer_rows8_bytes();return bytes;
}
bool LlamaModel::set_integer_iq4_qkv(bool enabled) {
    auto clear=[&]{for(auto& l:impl_->layers)for(Matrix* m:{&l.q,&l.k,&l.v})m->clear_q8_integer_rows8();};
    if(!enabled){clear();return true;}
    bool any=false;
    try {for(auto& l:impl_->layers)for(Matrix* m:{&l.q,&l.k,&l.v})if(m->type()==20){if(!m->prepare_q8_integer_rows8()){clear();return false;}any=true;}}
    catch(...){clear();throw;}
    return any;
}
std::size_t LlamaModel::integer_iq4_qkv_bytes() const {
    std::size_t bytes=0;for(const auto& l:impl_->layers)bytes+=l.q.q8_integer_rows8_bytes()+l.k.q8_integer_rows8_bytes()+l.v.q8_integer_rows8_bytes();return bytes;
}
bool LlamaModel::set_integer_iq4_ffn(bool enabled) {
    bool any=false;
    if(!enabled){for(auto& l:impl_->layers){l.gate.clear_q8_integer_rows8();l.up.clear_q8_integer_rows8();}return true;}
    try {for(auto& l:impl_->layers)for(Matrix* m:{&l.gate,&l.up})if(m->type()==20){if(!m->prepare_q8_integer_rows8())return false;any=true;}}
    catch(...){for(auto& l:impl_->layers){l.gate.clear_q8_integer_rows8();l.up.clear_q8_integer_rows8();}throw;}
    return any;
}
std::size_t LlamaModel::integer_iq4_ffn_bytes() const {
    std::size_t bytes=0;for(const auto& l:impl_->layers)bytes+=l.gate.q8_integer_rows8_bytes()+l.up.q8_integer_rows8_bytes();return bytes;
}
bool LlamaModel::set_integer_q8_head(bool enabled) {
    auto& head=(impl_->output?*impl_->output:*impl_->embedding);
    if(!enabled){head.clear_q8_integer_rows8();return true;}return head.prepare_q8_integer_rows8();
}
std::size_t LlamaModel::integer_q8_head_bytes() const {return (impl_->output?*impl_->output:*impl_->embedding).q8_integer_rows8_bytes();}
void LlamaModel::set_packed_head_four(bool enabled) { (impl_->output?*impl_->output:*impl_->embedding).set_q8_rows8_four(enabled); }
void LlamaModel::set_packed_head_f16c(bool enabled) {
    auto& head=(impl_->output?*impl_->output:*impl_->embedding);head.set_q8_rows8_f16c(enabled);
}
std::size_t LlamaModel::packed_q8_head_bytes() const {
    const auto& head=(impl_->output?*impl_->output:*impl_->embedding);return head.q8_fp32_rows8_bytes();
}
ActivationPolicy LlamaModel::activation_policy() const {return impl_->ggml_q8_activations?ActivationPolicy::ExperimentalGgmlQ8:impl_->q8_activations?ActivationPolicy::ExperimentalQ8:ActivationPolicy::FP32;}
void LlamaModel::set_q8_activations(bool enabled) { if(impl_->pos && (enabled!=impl_->q8_activations || impl_->ggml_q8_activations)) throw std::logic_error("reset before changing activation precision");impl_->q8_activations=enabled;impl_->ggml_q8_activations=false; }
void LlamaModel::set_ggml_q8_head(bool enabled) { if(impl_->pos && enabled!=impl_->ggml_q8_head)throw std::logic_error("reset before changing activation precision");impl_->ggml_q8_head=enabled; }
void LlamaModel::set_ggml_q8_activations(bool enabled) {if(impl_->pos && (enabled!=impl_->ggml_q8_activations || enabled!=impl_->q8_activations))throw std::logic_error("reset before changing activation precision");impl_->ggml_q8_activations=enabled;impl_->q8_activations=enabled;}
void LlamaModel::set_prefill_attention(PrefillAttention mode) {
    if(mode!=PrefillAttention::Strided && mode!=PrefillAttention::TiledOnline) throw std::invalid_argument("invalid attention mode");
    impl_->prefill_attention=mode;
}
void LlamaModel::reset() { for(auto& l:impl_->layers) l.cache.reset(); impl_->pos=0; }
std::size_t LlamaModel::position() const { return impl_->pos; }
std::size_t LlamaModel::vocab_size() const { return impl_->vocab; }
}

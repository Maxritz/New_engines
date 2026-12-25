#include "engine/llama_model.h"
#include "engine/memory_preflight.h"
#include "engine/gguf.h"
#include "engine/cpu.h"
#include "engine/ops.h"
#include "engine/tensor.h"
#include "engine/thread_pool.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#if !defined(ENGINE_DISABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ENGINE_LLAMA_X86 1
#endif
#include <limits>
#include <future>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <unordered_map>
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
#ifdef ENGINE_LLAMA_X86
__attribute__((target("avx2")))
bool finite_logits_avx2(const float* x,std::size_t n) {
    const auto exponent=_mm256_set1_epi32(0x7f800000);std::size_t i=0;
    for(;n-i>=8;i+=8){auto bits=_mm256_castps_si256(_mm256_loadu_ps(x+i));
        auto is_nonfinite=_mm256_cmpeq_epi32(_mm256_and_si256(bits,exponent),exponent);
        if(_mm256_movemask_epi8(is_nonfinite))return false;}
    for(;i<n;++i)if(!std::isfinite(x[i]))return false;
    return true;
}
#endif
bool finite_logits(const float* x,std::size_t n) {
#ifdef ENGINE_LLAMA_X86
    if(cpu_features().avx2)return finite_logits_avx2(x,n);
#endif
    for(std::size_t i=0;i<n;++i)if(!std::isfinite(x[i]))return false;
    return true;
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
// Exact prompt-prefix cache (opt-in): deep-copied per-layer KV state
// snapshots, keyed by committed token prefix. No fuzzy matching, no windowed
// or speculative state is cached. kMaxPrefixCacheEntries bounds the number of
// retained snapshots; a snapshot over 1 GiB is kept alone (evicting the
// others) per the same rule ROCMinfer documents.
struct PrefixCacheEntry {
    std::vector<std::int32_t> tokens;  // committed token prefix
    std::vector<KVCache> layers;       // deep-copied per-layer caches
    std::uint64_t bytes = 0;           // logical packed storage bytes
};
struct Layer {
    std::vector<float> anorm,fnorm,qnorm,knorm;
    Matrix q,k,v,o,gate,up,down;
    std::unique_ptr<Matrix> router; // Present only for supported Llama MoE layers.
    KVCache cache;
    Layer(std::vector<float> a,std::vector<float> f,Matrix q_,Matrix k_,Matrix v_,Matrix o_,Matrix gate_,Matrix up_,Matrix down_,std::size_t kv_width,std::size_t context,std::size_t head_dim)
      : anorm(std::move(a)),fnorm(std::move(f)),q(std::move(q_)),k(std::move(k_)),v(std::move(v_)),o(std::move(o_)),gate(std::move(gate_)),up(std::move(up_)),down(std::move(down_)),cache(kv_width,context,KVPrecision::FP32,head_dim) {}
};
}
struct LlamaModel::Impl {
    std::size_t width,hidden,heads,kv_heads,head_dim,q_width,kv_width,context,vocab,pos=0;
    bool qwen3moe=false;
    std::size_t expert_count=0,expert_used=0;
    float epsilon,rope_base;
    Trace* trace=nullptr;
    TensorObserver observer=nullptr; void* observer_user=nullptr; bool observe_all_prefill=false;
    MoeRouteObserver route_observer=nullptr; void* route_observer_user=nullptr;
    MoeRouteWeightObserver route_weight_observer=nullptr; void* route_weight_observer_user=nullptr;
    void observe(const char* name,std::size_t layer,const float* data,std::size_t count) const {
        if(observer)observer(observer_user,name,layer,data,count);
    }
    std::unique_ptr<ThreadPool> pool;
    std::shared_ptr<ExpertFileCache> expert_cache;
    bool prefetch_next_layer=false,expert_decode_phase=true;
    std::size_t expert_split_hidden=0,expert_cache_budget=0;bool draft_lookahead=false;
    void set_expert_phase(ExpertCachePhase phase){if(expert_cache){expert_cache->set_phase(phase);expert_decode_phase=phase==ExpertCachePhase::Decode;}}
    bool split_history_attention=false;
    // Windowed sink attention (opt-in). Applied identically in prefill (both
    // strided and tiled paths) and decode paths. RoPE is applied at absolute
    // stream position by the existing prepare_qk.
    std::size_t windowed_sinks=0, windowed_window=0;
    float v_prune_margin=0.0f;
    // Opt-in approximation flags (off by default, output-changing).
    std::size_t moe_top_k_cap_=0;      // >0: cap routed experts/token (0=off)
    bool head_screen_=false;           // >0: 2-level head screen (off default)
    std::size_t head_screen_candidates_=0;  // 0 -> default (kDefaultScreenCandidates)
    std::vector<std::uint8_t> head_screen_fp16;  // lazy fp16-rounded head copy
    bool head_screen_built_=false;      // true once the fp16 screen copy exists
    bool fused_ffn=false;
    bool auto_fused_ffn=true;
    bool short_prefill_parallel=false;
    bool fused_qkv=false;
    bool decode_ffn_parallel=false;
    bool q8_activations=false;
    bool ggml_q8_activations=false;
    bool ggml_q8_head=true;
    PrefillAttention prefill_attention=PrefillAttention::Strided;
    std::unique_ptr<Matrix> embedding,output;
    std::vector<float> output_norm;
    std::vector<Layer> layers;
    // Declared after layers: future destruction waits before layers are destroyed.
    std::future<void> expert_prefetch_job;
    struct Sequence {
        std::size_t position=0;
        std::vector<KVCache> caches;
        Sequence(std::size_t count,std::size_t width,std::size_t context,KVPrecision precision=KVPrecision::FP32,std::size_t head_dim=0) {
            caches.reserve(count);for(std::size_t i=0;i<count;++i)caches.emplace_back(width,context,precision,head_dim);
        }
    };
    KVPrecision kv_precision_ = KVPrecision::FP32;
    // Prefix cache state (see PrefixCacheEntry above).
    bool prefix_cache_enabled_ = false;
    std::vector<PrefixCacheEntry> prefix_cache_entries;
    std::size_t prefix_cache_restore_hits = 0;
    static constexpr std::size_t kMaxPrefixCacheEntries = 4;
    static constexpr std::uint64_t kPrefixCacheSoloBytes = 1ull << 30;  // 1 GiB
    void prefix_cache_commit(const std::vector<std::int32_t>& tokens) {
        if (!prefix_cache_enabled_ || tokens.empty() || tokens.size() != pos) return;
        // Skip a duplicate commit of an identical entry (same tokens).
        for (const auto& existing : prefix_cache_entries)
            if (existing.tokens == tokens) return;
        PrefixCacheEntry entry;
        entry.tokens = tokens;
        entry.layers.reserve(layers.size());
        for (auto& layer : layers) {
            entry.layers.emplace_back(layer.cache);
            entry.bytes += layer.cache.storage_bytes();
        }
        if (entry.bytes > kPrefixCacheSoloBytes) {
            prefix_cache_entries.clear();
            prefix_cache_entries.emplace_back(std::move(entry));
            return;
        }
        // Keep smaller entries; drop any oversized (kept-alone) ones.
        prefix_cache_entries.erase(std::remove_if(prefix_cache_entries.begin(), prefix_cache_entries.end(),
                                                 [](const PrefixCacheEntry& x) { return x.bytes > kPrefixCacheSoloBytes; }),
                                   prefix_cache_entries.end());
        while (prefix_cache_entries.size() >= kMaxPrefixCacheEntries) prefix_cache_entries.erase(prefix_cache_entries.begin());
        prefix_cache_entries.emplace_back(std::move(entry));
    }
    // LRU: move index to the back (most recently used).
    void prefix_cache_touch(std::size_t index) {
        if (index >= prefix_cache_entries.size()) return;
        auto e = std::move(prefix_cache_entries[index]);
        prefix_cache_entries.erase(prefix_cache_entries.begin() + index);
        prefix_cache_entries.push_back(std::move(e));
    }
    // Index of the longest exact-prefix entry applicable to `tokens`, or
    // `npos` when no restore applies: fresh default sequence only (pos==0),
    // strictly-shorter prefix, multi-token input.
    std::size_t prefix_cache_restore(const std::vector<std::int32_t>& tokens, std::vector<std::int32_t>& remaining) {
        if (!prefix_cache_enabled_ || pos != 0 || tokens.size() < 2) return std::numeric_limits<std::size_t>::max();
        std::size_t best_len = 0, best_index = std::numeric_limits<std::size_t>::max();
        for (std::size_t i = 0; i < prefix_cache_entries.size(); ++i) {
            const auto& entry = prefix_cache_entries[i];
            const auto& et = entry.tokens;
            if (et.empty() || et.size() >= tokens.size()) continue;
            if (std::equal(et.begin(), et.end(), tokens.begin()) && et.size() > best_len) { best_len = et.size(); best_index = i; }
        }
        if (best_index == std::numeric_limits<std::size_t>::max()) return std::numeric_limits<std::size_t>::max();
        const auto& entry = prefix_cache_entries[best_index];
        remaining.assign(tokens.begin() + best_len, tokens.end());
        for (std::size_t i = 0; i < layers.size(); ++i) layers[i].cache = entry.layers[i];
        pos = best_len;
        prefix_cache_touch(best_index);
        ++prefix_cache_restore_hits;
        return best_len;
    }
    std::unordered_map<std::uint64_t,Sequence> sequences;
    bool any_position() const {
        if(pos)return true;
        for(const auto& item:sequences)if(item.second.position)return true;
        return false;
    }
    // Reused per-instance buffers. A model is single-submitter/non-reentrant.
    struct Scratch {std::vector<float> x,norm,q,k,v,attn,proj,gate,up,down,kv_k,kv_v;std::vector<double> scores;} scratch;
    std::vector<float> rope_cache;
    std::vector<float> moe_gate,moe_up,moe_out,moe_weights,continuous_logits;
    struct MoeWorkerScratch {std::vector<float> in,gate,up,out;std::vector<std::size_t> slots;};
    std::vector<MoeWorkerScratch> moe_workers;
    MoeScratchStats moe_stats;
    void reconcile_moe_scratch() noexcept {
        std::size_t bytes=0;const auto max=std::numeric_limits<std::size_t>::max();
        auto add=[&](std::size_t count,std::size_t size){if(count>(max-bytes)/size)bytes=max;else bytes+=count*size;};
        for(const auto& w:moe_workers){add(w.in.capacity(),sizeof(float));add(w.gate.capacity(),sizeof(float));
            add(w.up.capacity(),sizeof(float));add(w.out.capacity(),sizeof(float));add(w.slots.capacity(),sizeof(std::size_t));}
        if(bytes>moe_stats.limit_bytes){std::vector<MoeWorkerScratch>().swap(moe_workers);moe_stats.retained_bytes=0;++moe_stats.evictions;}
        else {moe_stats.retained_bytes=bytes;moe_stats.peak_bytes=std::max(moe_stats.peak_bytes,bytes);}
    }

    const float* rope_for(std::size_t begin,std::size_t count) {
        if(begin>context || count>context-begin || begin+count>std::numeric_limits<std::size_t>::max()/head_dim)
            throw std::overflow_error("RoPE cache dimensions overflow");
        const auto end=begin+count, old=rope_cache.size()/head_dim;
        if(end>old){rope_cache.resize(end*head_dim);for(std::size_t p=old;p<end;++p)prepare_rope(rope_cache.data()+p*head_dim,head_dim,p,rope_base);}
        return rope_cache.data()+begin*head_dim;
    }
    Impl(const std::string& path,std::size_t ctx,std::uint64_t limit,const CpuExpertOffload* offload=nullptr) {
        // Memory preflight (fail-closed, docs/MEMORY_PREFLIGHT.md): refuse the
        // load before the file is read. Conservative upper bound = the weight
        // limit (weights + KV + scratch), documented as such.
        preflight_load(path, limit);
        gguf::TensorFile source(path);
        const auto& m=source.model();
        if(offload){expert_cache=std::make_shared<ExpertFileCache>(path,offload->cache_bytes);prefetch_next_layer=offload->prefetch_next_layer;expert_cache_budget=offload->cache_bytes;expert_split_hidden=offload->split_hidden;draft_lookahead=offload->draft_lookahead;}
        const auto* arch=find_meta(m,"general.architecture");
        if(!arch || arch->type!=8 || (arch->value!="llama" && arch->value!="qwen3moe")) throw std::runtime_error("unsupported architecture");
        // Folded weights require activation and embedding basis transforms.
        // Until this graph implements them, never silently run altered weights.
        for(const auto& entry:m.metadata)if(entry.key.rfind("prism.hadamard.",0)==0)
            throw std::runtime_error("unsupported prism.hadamard transformed weights");
        qwen3moe=arch->value=="qwen3moe"; const std::string a=arch->value+".";
        if(qwen3moe) {
            // Other Qwen variants may change routing, attention, or RoPE.
            // Do not silently ignore architecture-specific semantic metadata.
            const std::unordered_set<std::string> allowed={
                "block_count","context_length","embedding_length","feed_forward_length",
                "attention.head_count","attention.head_count_kv","attention.key_length",
                "attention.value_length","attention.layer_norm_rms_epsilon","rope.freq_base",
                "rope.dimension_count","expert_count","expert_used_count","expert_feed_forward_length"};
            for(const auto& entry:m.metadata)if(entry.key.rfind(a,0)==0 && !allowed.count(entry.key.substr(a.size())))
                throw std::runtime_error("unsupported Qwen3 MoE metadata: "+entry.key);
        }
        width=u32(m,a+"embedding_length"); hidden=u32(m,a+"feed_forward_length"); heads=u32(m,a+"attention.head_count");
        kv_heads=u32(m,a+"attention.head_count_kv",heads); const auto count=u32(m,a+"block_count");
        const auto train_ctx=u32(m,a+"context_length");
        if(!width || !hidden || !heads || !kv_heads || heads%kv_heads || (!qwen3moe && width%heads) || !count || count>1024 || !ctx || !train_ctx || ctx>train_ctx)
            throw std::runtime_error("invalid Llama dimensions or context");
        head_dim=qwen3moe?u32(m,a+"attention.key_length",width/heads):width/heads;
        if(!head_dim || heads>std::numeric_limits<std::size_t>::max()/head_dim || kv_heads>std::numeric_limits<std::size_t>::max()/head_dim || (qwen3moe && u32(m,a+"attention.value_length",head_dim)!=head_dim)) throw std::runtime_error("invalid attention dimensions");
        q_width=head_dim*heads;
        if(head_dim%2 || u32(m,a+"rope.dimension_count",head_dim)!=head_dim) throw std::runtime_error("only full even-dimensional RoPE is supported");
        expert_count=u32(m,a+"expert_count",0);
        if(qwen3moe && !expert_count)throw std::runtime_error("Qwen3 MoE requires experts");
        if(expert_count) {
            expert_used=u32(m,a+"expert_used_count");
            if(expert_count<2 || expert_count>1024 || !expert_used || expert_used>expert_count)
                throw std::runtime_error("invalid or unsupported MoE expert counts");
            if(qwen3moe) {
                if(!find_meta(m,a+"expert_feed_forward_length") && hidden%expert_used)
                    throw std::runtime_error("expert width is not divisible by expert count used");
                hidden=u32(m,a+"expert_feed_forward_length",hidden/expert_used);
                if(!hidden)throw std::runtime_error("invalid expert width");
            }
        }
        if(expert_count) for(const auto& entry:m.metadata)
            if(entry.key.rfind(a+"expert_",0)==0 && entry.key!=a+"expert_count" && entry.key!=a+"expert_used_count" && !(qwen3moe && entry.key==a+"expert_feed_forward_length"))
                throw std::runtime_error("unsupported MoE metadata: "+entry.key);
        if(find_meta(m,a+"rope.scaling.type") || find_meta(m,a+"attention.layer_norm_epsilon") || find_meta(m,a+"attention.scale"))
            throw std::runtime_error("unsupported RoPE scaling, attention scaling or norm variant");
        epsilon=real(m,a+"attention.layer_norm_rms_epsilon",0); rope_base=real(m,a+"rope.freq_base",10000);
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
            return source.read(name,desc.byte_size);
        };
        auto matrix=[&](const std::string& name,std::size_t cols,std::size_t rows) { return Matrix(read(name,{cols,rows})); };
        auto expert_matrix=[&](const std::string& name,std::size_t cols,std::size_t rows) {
            if(rows>std::numeric_limits<std::size_t>::max()/expert_count) throw std::overflow_error("expert dimensions overflow");
            if(expert_cache){
                const auto& desc=tensor(m,name);
                if(desc.dimensions!=std::vector<std::uint64_t>{cols,rows,expert_count} || !desc.byte_size || desc.byte_size>std::numeric_limits<std::size_t>::max())throw std::runtime_error("invalid expert tensor shape/type: "+name);
                used.insert(name);gguf::TensorData data{desc,{}};data.descriptor.dimensions={cols,rows*expert_count};
                return Matrix(std::move(data),expert_cache,m.data_offset+desc.offset);
            }
            auto data=read(name,{cols,rows,expert_count}); data.descriptor.dimensions={cols,rows*expert_count};
            return Matrix(std::move(data));
        };
        auto norm=[&](const std::string& name,std::size_t dim) {
            auto data=read(name,{dim});
            if(data.descriptor.type!=0 && data.descriptor.type!=1) throw std::runtime_error("unsupported norm type: "+name);
            data.descriptor.dimensions.push_back(1); Matrix mat(std::move(data)); std::vector<float> v(dim); mat.row(0,v.data()); return v;
        };
        embedding=std::make_unique<Matrix>(matrix("token_embd.weight",width,vocab));
        output_norm=norm("output_norm.weight",width);
        bool has_output=false; for(const auto& t:m.tensors) if(t.name=="output.weight") has_output=true;
        if(has_output) output=std::make_unique<Matrix>(matrix("output.weight",width,vocab));
        layers.reserve(count);
        for(std::size_t i=0;i<count;++i) {
            const auto prefix="blk."+std::to_string(i)+".";
            auto a=norm(prefix+"attn_norm.weight",width), f=norm(prefix+"ffn_norm.weight",width);
            auto q=matrix(prefix+"attn_q.weight",width,q_width), k=matrix(prefix+"attn_k.weight",width,kv_width), v=matrix(prefix+"attn_v.weight",width,kv_width);
            auto o=matrix(prefix+"attn_output.weight",q_width,width);
            auto gate=expert_count?expert_matrix(prefix+"ffn_gate_exps.weight",width,hidden):matrix(prefix+"ffn_gate.weight",width,hidden);
            auto up=expert_count?expert_matrix(prefix+"ffn_up_exps.weight",width,hidden):matrix(prefix+"ffn_up.weight",width,hidden);
            auto down=expert_count?expert_matrix(prefix+"ffn_down_exps.weight",hidden,width):matrix(prefix+"ffn_down.weight",hidden,width);
            layers.emplace_back(std::move(a),std::move(f),std::move(q),std::move(k),std::move(v),std::move(o),std::move(gate),std::move(up),std::move(down),kv_width,context,head_dim);
            if(expert_split_hidden && (!expert_count || expert_split_hidden>=hidden || expert_split_hidden%layers.back().down.column_block()))
                throw std::invalid_argument("expert split must be within hidden width and quantization aligned");
            if(qwen3moe){layers.back().qnorm=norm(prefix+"attn_q_norm.weight",head_dim);layers.back().knorm=norm(prefix+"attn_k_norm.weight",head_dim);}
            if(expert_count) layers.back().router=std::make_unique<Matrix>(matrix(prefix+"ffn_gate_inp.weight",width,expert_count));
        }
        for(const auto& t:m.tensors) if(!used.count(t.name)) throw std::runtime_error("unsupported extra tensor: "+t.name);
    }
    struct Packed {
        std::vector<Q8ActivationBlock> ordinary,k,affine;
        bool ggml=false;
        const Q8ActivationBlock* for_matrix(const Matrix& m) const {
            if(!m.supports_q8_activations())return nullptr;
            if(ggml && m.type()==7)return affine.empty()?nullptr:affine.data();
            if(ggml && (m.type()==12 || m.type()==14))return k.empty()?nullptr:k.data();
            return ordinary.empty()?nullptr:ordinary.data();
        }
    };
    unsigned pack_need(const Matrix& m) const {
        if(!m.supports_q8_activations())return 0;
        if(m.type()==14 && !ggml_q8_activations)return 0;
        if(ggml_q8_activations && m.type()==7)return 4u;
        return ggml_q8_activations && (m.type()==12 || m.type()==14)?2u:1u;
    }
    Packed pack_if(unsigned wanted,const float* input,std::size_t n,std::size_t cols,bool record_trace=true) {
        Packed p;p.ggml=ggml_q8_activations;
        if(!q8_activations || !wanted || cols%32)return p;
        TraceScope scope(record_trace?trace:nullptr,TraceOp::ActivationPack);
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
            pool->run(matrix.rows(),[&](std::size_t a,std::size_t b){matrix.multiply_rows(input,output+a,a,b-a);});
        } else matrix.multiply_rows(input,output,0,matrix.rows());
    }
    void project_batch(const Matrix& matrix,const float* input,float* output,std::size_t n,const Packed* p=nullptr) {
        const auto* packed=p?p->for_matrix(matrix):nullptr;
        // For one four-token tile, token partitioning leaves workers idle.
        // Split large Q8 projections by rows, writing directly to each token's
        // final stride; avoid extra packing and output copies.
        if(!q8_activations && n==4 && matrix.type()==8 && matrix.rows()>=8192 &&
           pool && pool->size()>1 && cpu_features().avx2 && cpu_features().fma) {
            const bool use_packed=matrix.q8_fp32_rows8_bytes()!=0 && cpu_features().f16c;
            if(use_packed) {
                const auto groups=matrix.rows()/8+(matrix.rows()%8!=0);
                pool->run(groups,[&](std::size_t a,std::size_t b){const auto first=a*8,last=std::min(matrix.rows(),b*8);
                    if(!matrix.multiply_batch4_q8_packed_rows_strided(input,output+first,first,last-first,matrix.rows()))
                        throw std::runtime_error("packed Q8 batch unavailable");
                });
            } else pool->run(matrix.rows(),[&](std::size_t a,std::size_t b){
                if(!matrix.multiply_batch4_q8_rows_strided(input,output+a,a,b-a,matrix.rows()))
                    throw std::runtime_error("strided Q8 batch unavailable");
            });
            return;
        }
        // Large Q6_K output projections otherwise use one four-token tile on
        // one worker. Split rows while retaining the same batch-four dot order.
        if(!q8_activations && n==4 && matrix.type()==14 && matrix.rows()>=8192 &&
           pool && pool->size()>1 && cpu_features().avx2 && cpu_features().fma) {
            pool->run(matrix.rows(),[&](std::size_t a,std::size_t b){
                if(!matrix.multiply_batch4_q6_rows_strided(input,output+a,a,b-a,matrix.rows()))
                    throw std::runtime_error("strided Q6 batch unavailable");
            });
            return;
        }
        // Four-input Q4_K/Q6_K projections: split rows across workers. The
        // compact per-partition result is copied to the token-major stride.
        if(!q8_activations && n==4 && (matrix.type()==12 || matrix.type()==14) &&
           matrix.rows()>=1024 && matrix.rows()<8192 && pool && pool->size()>1 &&
           cpu_features().avx2 && cpu_features().fma) {
            std::vector<float> scratch(n*matrix.rows());
            pool->run(matrix.rows(),[&](std::size_t a,std::size_t b){
                const auto count=b-a;if(!count)return;
                auto* tmp=scratch.data()+n*a;
                matrix.multiply_batch_rows(input,tmp,n,a,count);
                for(std::size_t t=0;t<n;++t)std::copy_n(tmp+t*count,count,output+t*matrix.rows()+a);
            });
            return;
        }
        // Experimental Q8 four-token output head: partition independent inputs.
        if(packed && n==4 && matrix.rows()>=8192 && pool && pool->size()==2) {
            pool->run(2,[&](std::size_t a,std::size_t b){const auto start=2*a,end=2*b;
                matrix.multiply_q8(packed+start*(matrix.cols()/32),output+start*matrix.rows(),end-start);});
            return;
        }
        // Partition prefill/batch projections by output rows instead of token
        // tiles so each worker streams only its 1/P share of the weight matrix
        // from DRAM/L3 rather than every worker re-reading the full matrix.
        if(pool && pool->size()>1 && matrix.rows()>=pool->size()*8 &&
           (!q8_activations || (packed && matrix.supports_q8_activations()))) {
            const auto rows=matrix.rows();
            const auto rows_per_block=(packed && matrix.supports_q8_activations() && matrix.type()==8)?std::size_t(8):std::size_t(1);
            const auto groups=(rows+rows_per_block-1)/rows_per_block;
            if(groups>=pool->size()) {
                std::vector<float> scratch(n*rows);
                pool->run(groups,[&](std::size_t ga,std::size_t gb){
                    const auto a=ga*rows_per_block,b=std::min(rows,gb*rows_per_block);
                    const auto count=b-a;if(!count)return;
                    auto* tmp=scratch.data()+n*a;
                    if(packed && matrix.supports_q8_activations())
                        matrix.multiply_q8_rows(packed,tmp,n,a,count);
                    else
                        matrix.multiply_batch_rows(input,tmp,n,a,count,BatchConversion::Default);
                    for(std::size_t t=0;t<n;++t)
                        std::copy_n(tmp+t*count,count,output+t*rows+a);
                });
                return;
            }
        }
        const auto tiles=n/4+(n%4!=0);
        auto work=[&](std::size_t start,std::size_t count) {
            if(packed && matrix.supports_q8_activations()) matrix.multiply_q8(packed+start*(matrix.cols()/32),output+start*matrix.rows(),count);
            else if(q8_activations) for(std::size_t i=0;i<count;++i) matrix.multiply(input+(start+i)*matrix.cols(),output+(start+i)*matrix.rows());
            else matrix.multiply_batch(input+start*matrix.cols(),output+start*matrix.rows(),count,BatchConversion::Default);
        };
        if(pool && pool->size()>1 && tiles>=pool->size() && n>=8) {
            pool->run(tiles,[&](std::size_t a,std::size_t b){const auto start=a*4,end=std::min(n,b*4);work(start,end-start);});
        } else work(0,n);
    }
    // 2-level output-head screen (opt-in approximation, off by default).
    // Screen pass: score every vocabulary row against a lazily-built copy of
    // the head where every weight is rounded to IEEE-754 binary16 (2 bytes/
    // weight; fp32 arithmetic over the rounded weights — an fp16-weight
    // approximation, NOT Veltra's 2-bit screen, and NOT a bit-parity claim).
    // Exact re-rank: the top `head_screen_candidates()` rows are then
    // re-scored from the full fp32 head (multiply_rows). Non-candidate rows
    // keep the screened scores, so logits are NOT bit-identical to the plain
    // head. Candidate count 0 (default) uses 128; a count >= vocab re-ranks
    // everything, which reproduces the plain head bit-for-bit.
    void build_head_screen_(const Matrix& head) {
        const std::size_t nbytes=vocab*width*2;
        head_screen_fp16.resize(nbytes);
        std::vector<float> row_scratch(width);
        for(std::size_t r=0;r<vocab;++r) {
            head.row(r,row_scratch.data());
            std::uint8_t* dst=head_screen_fp16.data()+r*width*2;
            for(std::size_t c=0;c<width;++c) {
                const auto h=fp32_to_fp16_bits(row_scratch[c]);
                dst[c*2]=std::uint8_t(h); dst[c*2+1]=std::uint8_t(h>>8);
            }
        }
    }
    void project_head(const float* norm_data, std::vector<float>& logits, std::size_t count) {
        const auto& head=(output?*output:*embedding);
        if(!head_screen_) {
            auto hq=pack_if(ggml_q8_activations && !ggml_q8_head?0:pack_need(head),norm_data,count,width);
            if(count==1) project(head,norm_data,logits.data(),&hq);
            else project_batch(head,norm_data,logits.data(),count,&hq);
            return;
        }
        if(!count) throw std::logic_error("project_head requires at least one row");
        if(!head_screen_built_) { build_head_screen_(head); head_screen_built_=true; }
        const auto K=std::min<std::size_t>(head_screen_candidates_ ? head_screen_candidates_ : 128, vocab);
        std::vector<float> screen_row(vocab);
        std::vector<std::size_t> order(vocab);std::iota(order.begin(),order.end(),0);
        std::vector<float> row_scratch(1);
        logits.resize(count*vocab);
        for(std::size_t t=0;t<count;++t) {
            const float* norm_t=norm_data+t*width;
            for(std::size_t r=0;r<vocab;++r) {
                const std::uint8_t* w=head_screen_fp16.data()+r*width*2;
                float sum=0.0f;
                for(std::size_t c=0;c<width;++c) sum+=fp16_to_fp32(w+c*2)*norm_t[c];
                screen_row[r]=sum;
            }
            std::partial_sort(order.begin(),order.begin()+K,order.end(),[&](std::size_t a,std::size_t b){return screen_row[a]>screen_row[b];});
            std::copy(screen_row.begin(),screen_row.end(),logits.data()+t*vocab);
            for(std::size_t k=0;k<K;++k) {
                const auto r=order[k];
                head.multiply_rows(norm_t,row_scratch.data(),r,1);
                logits[t*vocab+r]=row_scratch[0];
            }
        }
    }
    void project_ffn_fused(const Layer& layer,const float* input,float* gate,float* up,std::size_t n,const Packed* p=nullptr,float* observed_gate=nullptr) {
        const auto* pg=p?p->for_matrix(layer.gate):nullptr;
        const auto* pu=p?p->for_matrix(layer.up):nullptr;
        const auto tiles=n/8+(n%8!=0);
        auto work=[&](std::size_t a,std::size_t b) {
            for(auto tile=a;tile<b;++tile) {
                const auto start=tile*8,count=std::min<std::size_t>(8,n-start);
                if(pg)layer.gate.multiply_q8(pg+start*(width/32),gate+start*hidden,count);
                else layer.gate.multiply_batch(input+start*width,gate+start*hidden,count,BatchConversion::Default);
                if(pu)layer.up.multiply_q8(pu+start*(width/32),up+start*hidden,count);
                else layer.up.multiply_batch(input+start*width,up+start*hidden,count,BatchConversion::Default);
                if(observed_gate)std::copy_n(gate+start*hidden,count*hidden,observed_gate+start*hidden);
                silu_multiply(gate+start*hidden,up+start*hidden,gate+start*hidden,count*hidden);
            }
        };
        if(short_prefill_parallel && pool && pool->size()==2 && n==8) {
            pool->run(2,[&](std::size_t a,std::size_t b){for(auto job=a;job<b;++job) {
                const auto& m=job==0?layer.gate:layer.up; float* dst=job==0?gate:up;
                const auto* packed=job==0?pg:pu;
                if(packed)m.multiply_q8(packed,dst,n);
                else m.multiply_batch(input,dst,n,BatchConversion::Default);
            }});
            if(observed_gate)std::copy_n(gate,n*hidden,observed_gate);
            silu_multiply(gate,up,gate,n*hidden);
        } else if(pool && pool->size()>1 && tiles>=pool->size() && n>=16)pool->run(tiles,work);else work(0,tiles);
    }
    void prepare_qk(Layer& layer,float* q,float* k,const float* angles) {
        if(!qwen3moe){
            for(std::size_t h=0;h<heads;++h)apply_rope(q+h*head_dim,angles,head_dim);
            for(std::size_t h=0;h<kv_heads;++h)apply_rope(k+h*head_dim,angles,head_dim);
            return;
        }
        for(std::size_t h=0;h<heads;++h)rms_norm_ggml(q+h*head_dim,layer.qnorm.data(),q+h*head_dim,head_dim,epsilon);
        for(std::size_t h=0;h<kv_heads;++h)rms_norm_ggml(k+h*head_dim,layer.knorm.data(),k+h*head_dim,head_dim,epsilon);
        auto rotate=[&](float* x){
            for(std::size_t i=0;i<head_dim/2;++i){const float a=x[i],b=x[i+head_dim/2],c=angles[2*i],s=angles[2*i+1];x[i]=a*c-b*s;x[i+head_dim/2]=a*s+b*c;}};
        for(std::size_t h=0;h<heads;++h)rotate(q+h*head_dim);
        for(std::size_t h=0;h<kv_heads;++h)rotate(k+h*head_dim);
    }
    // Softmax/top-k routing with independent expert weights and FP32 activations.
    // The general path groups tokens by selected expert for batched projection,
    // then combines outputs in per-token routing order.
    void hint_expert(Layer& l,std::size_t e) {
        if(!expert_split_hidden){l.gate.prefetch_rows(e*hidden,hidden);l.up.prefetch_rows(e*hidden,hidden);l.down.prefetch_rows(e*width,width);return;}
        const auto top=expert_split_hidden,bottom=hidden-top;
        l.gate.prefetch_rows(e*hidden,top,true);l.up.prefetch_rows(e*hidden,top,true);
        l.down.prefetch_column_rows(e*width,width,0,top,true);
        l.gate.prefetch_rows(e*hidden+top,bottom);l.up.prefetch_rows(e*hidden+top,bottom);
        l.down.prefetch_column_rows(e*width,width,top,bottom);
    }
    // Split along the expert intermediate dimension. Each down projection
    // accumulates only its own quantization-aligned input columns; adding the
    // two FP32 partials can round differently from the unsplit dot product.
    void project_split_expert(Layer& l,const float* input,float* out,std::size_t n,std::size_t e) {
        const auto top=expert_split_hidden, bottom=hidden-top;
        if(n>std::numeric_limits<std::size_t>::max()/hidden || n>std::numeric_limits<std::size_t>::max()/width)
            throw std::overflow_error("split expert scratch overflow");
        std::future<void> bottom_hint;
        if(expert_decode_phase && expert_cache && expert_cache_budget)try{
            bottom_hint=std::async(std::launch::async,[&l,e,top,bottom,this]{
                try{l.gate.prefetch_rows(e*hidden+top,bottom);l.up.prefetch_rows(e*hidden+top,bottom);}catch(...){}
            });
        }catch(const std::system_error&){}
        std::vector<float> a(n*top),b(n*top),partial(n*width);
        // Both portions retain whole down-weight quantization blocks. Pack
        // once per input for gate/up and once per intermediate slice for down.
        const bool use_q8=ggml_q8_activations && l.gate.supports_q8_activations() &&
            l.up.supports_q8_activations() && l.down.supports_q8_activations();
        Packed input_pack;
        if(use_q8)input_pack=pack_if(pack_need(l.gate)|pack_need(l.up),input,n,width,false);
        const auto* gp=input_pack.for_matrix(l.gate);const auto* up=input_pack.for_matrix(l.up);
        if(gp && up){
            std::vector<float> intermediate(n*hidden);
            auto gated=[&](std::size_t begin,std::size_t size,bool priority){
                a.resize(n*size);b.resize(n*size);
                l.gate.multiply_q8_rows(gp,a.data(),n,e*hidden+begin,size,priority);
                l.up.multiply_q8_rows(up,b.data(),n,e*hidden+begin,size,priority);
                silu_multiply(a.data(),b.data(),a.data(),n*size);
                for(std::size_t t=0;t<n;++t)std::copy_n(a.data()+t*size,size,intermediate.data()+t*hidden+begin);
            };
            gated(0,top,true);if(bottom_hint.valid())bottom_hint.get();gated(top,bottom,false);
            auto down=pack_if(pack_need(l.down),intermediate.data(),n,hidden,false);
            if(const auto* dp=down.for_matrix(l.down)){
                l.down.multiply_q8_split_rows(dp,out,n,e*width,width,top);return;
            }
            // An unsupported down pack must fall back to the existing split
            // FP32 math, not silently change the selected expert.
        }
        auto part=[&](std::size_t begin,std::size_t size,float* dst,bool priority){
            a.resize(n*size);b.resize(n*size);
            l.gate.multiply_batch_rows(input,a.data(),n,e*hidden+begin,size,BatchConversion::Default,priority);
            l.up.multiply_batch_rows(input,b.data(),n,e*hidden+begin,size,BatchConversion::Default,priority);
            silu_multiply(a.data(),b.data(),a.data(),n*size);
            l.down.multiply_batch_column_rows(a.data(),dst,n,e*width,width,begin,size,priority);
        };
        part(0,top,out,true);if(bottom_hint.valid())bottom_hint.get();part(top,bottom,partial.data(),false);
        for(std::size_t i=0;i<n*width;++i)out[i]+=partial[i];
    }
    void project_moe(Layer& l,const float* input,float* output,std::size_t n,std::size_t layer) {
        // An optional predictor uses this normalized input with the next
        // router. Only one background hint job may be active; exact demand
        // reads always take precedence for correctness. Cache methods serialize.
        bool hint_available=true;
        if(expert_prefetch_job.valid()) {
            hint_available=expert_prefetch_job.wait_for(std::chrono::seconds(0))==std::future_status::ready;
            if(hint_available)expert_prefetch_job.get();
        }
        if(prefetch_next_layer && expert_cache && expert_decode_phase && layer+1<layers.size() && hint_available) {
            auto& next=layers[layer+1];std::vector<float> logits(expert_count);
            std::vector<std::size_t> ids(expert_count),predicted;std::vector<bool> hinted(expert_count,false);
            for(std::size_t t=0;t<n;++t){next.router->multiply(input+t*width,logits.data());
                if(!finite_logits(logits.data(),logits.size()))continue;
                std::iota(ids.begin(),ids.end(),0);
                std::partial_sort(ids.begin(),ids.begin()+expert_used,ids.end(),[&](auto a,auto b){return logits[a]>logits[b];});
                for(std::size_t k=0;k<expert_used;++k){const auto e=ids[k];if(!hinted[e]){hinted[e]=true;predicted.push_back(e);}}
            }
            if(!predicted.empty())try{
                auto* target=&next;
                expert_prefetch_job=std::async(std::launch::async,[this,target,predicted=std::move(predicted)]{
                    try{for(auto e:predicted)hint_expert(*target,e);}
                    catch(...){/* advisory failure: actual reads still determine success */}
                });
            }catch(const std::system_error&){/* inability to start hint does not change inference */}
        }
        // An active top-k cap routes through the general path so the cap
        // is applied uniformly (the 2-expert fast path must not bypass it).
        if(moe_top_k_cap_ && moe_top_k_cap_ < expert_used) {project_moe_topk(l,input,output,n,layer);return;}
        if(expert_count!=2 || expert_used!=2) {project_moe_topk(l,input,output,n,layer);return;}
        auto& gate=moe_gate; auto& up=moe_up; auto& expert_out=moe_out; auto& weights=moe_weights;
        gate.resize(n*hidden); up.resize(n*hidden); expert_out.resize(n*width); weights.resize(n*2);
        for(std::size_t t=0;t<n;++t) {
            float logits[2]; l.router->multiply(input+t*width,logits);
            if(!std::isfinite(logits[0]) || !std::isfinite(logits[1])) throw std::runtime_error("non-finite expert logits");
            const float maxlog=std::max(logits[0],logits[1]);
            float w0=std::exp(logits[0]-maxlog),w1=std::exp(logits[1]-maxlog);
            const float sum=w0+w1; w0/=sum; w1/=sum;
            const float selected_sum=std::max(w0+w1,6.103515625e-5f);
            weights[2*t]=w0/selected_sum; weights[2*t+1]=w1/selected_sum;
        }
        if(route_observer || route_weight_observer){
            if(n>std::numeric_limits<std::size_t>::max()/2)throw std::overflow_error("MoE route observer size overflow");
            std::vector<std::size_t> routes(n*2);std::vector<float> w(n*2);
            for(std::size_t t=0;t<n;++t){auto hi=weights[2*t]>=weights[2*t+1]?0u:1u,lo=hi^1;
                routes[2*t]=hi;routes[2*t+1]=lo;w[2*t]=weights[2*t+hi];w[2*t+1]=weights[2*t+lo];}
            if(route_observer)route_observer(route_observer_user,layer,routes.data(),n,2);
            if(route_weight_observer)route_weight_observer(route_weight_observer_user,layer,w.data(),n,2);
        }
        const bool packed_experts=ggml_q8_activations && !expert_split_hidden &&
            l.gate.supports_q8_activations() && l.up.supports_q8_activations() && l.down.supports_q8_activations();
        // For single-token decoding with two resident experts, parallelize the
        // independent expert projections rather than executing them serially.
        // Keep the same per-expert kernels and final accumulation order.
        if(n==1 && pool && pool->size()==2 && !expert_cache && !expert_split_hidden && !packed_experts) {
            std::vector<float> gates(2*hidden),ups(2*hidden),results(2*width);
            pool->run(2,[&](std::size_t begin,std::size_t end){
                for(std::size_t e=begin;e<end;++e){
                    float* g=gates.data()+e*hidden;float* u=ups.data()+e*hidden;
                    l.gate.multiply_batch_rows(input,g,1,e*hidden,hidden);
                    l.up.multiply_batch_rows(input,u,1,e*hidden,hidden);
                    silu_multiply(g,u,g,hidden);
                    l.down.multiply_batch_rows(g,results.data()+e*width,1,e*width,width);
                }
            });
            for(std::size_t i=0;i<width;++i)
                output[i]=weights[0]*results[i]+weights[1]*results[width+i];
            return;
        }
        // Match ggml activation arithmetic for the resident two-expert path.
        // Split-expert kernels still use their existing FP32 activation path;
        // file-backed unsplit experts use the same stored quantized rows.
        Packed packed_input;if(packed_experts)packed_input=pack_if(pack_need(l.gate)|pack_need(l.up),input,n,width);
        // Both experts are selected for every token, so each expert can reuse
        // the existing multi-token GEMM without padding or approximating routes.
        for(std::size_t e=0;e<2;++e) {
            if(packed_experts && packed_input.for_matrix(l.gate) && packed_input.for_matrix(l.up)) {
                l.gate.multiply_q8_rows(packed_input.for_matrix(l.gate),gate.data(),n,e*hidden,hidden);
                l.up.multiply_q8_rows(packed_input.for_matrix(l.up),up.data(),n,e*hidden,hidden);
                silu_multiply(gate.data(),up.data(),gate.data(),n*hidden);
                auto packed_down=pack_if(pack_need(l.down),gate.data(),n,hidden);
                if(const auto* packed=packed_down.for_matrix(l.down))l.down.multiply_q8_rows(packed,expert_out.data(),n,e*width,width);
                else l.down.multiply_batch_rows(gate.data(),expert_out.data(),n,e*width,width);
            } else if(expert_split_hidden)project_split_expert(l,input,expert_out.data(),n,e);
            else {l.gate.multiply_batch_rows(input,gate.data(),n,e*hidden,hidden);
            l.up.multiply_batch_rows(input,up.data(),n,e*hidden,hidden);
            silu_multiply(gate.data(),up.data(),gate.data(),n*hidden);
            l.down.multiply_batch_rows(gate.data(),expert_out.data(),n,e*width,width);}
            for(std::size_t t=0;t<n;++t) for(std::size_t i=0;i<width;++i) {
                const float v=weights[2*t+e]*expert_out[t*width+i];
                if(e==0)output[t*width+i]=v;else output[t*width+i]+=v;
            }
        }
    }
    void project_moe_topk(Layer& l,const float* input,float* output,std::size_t n,std::size_t layer) {
        // Opt-in top-k cap: keep only the top `used` experts per token (best
        // scores first) and renormalize their weights to sum to one. A cap
        // below expert_used is output-changing; a cap >= expert_used is a
        // no-op (already handled by the caller). The route observer reports
        // the executed (capped) routing — ids and weights are per-slot rows.
        const auto cap=moe_top_k_cap_;
        const auto used=cap ? std::min(cap,expert_used) : expert_used;
        const auto max=std::numeric_limits<std::size_t>::max();
        if(n>max/expert_count || n>max/used || n*used>max/width)
            throw std::overflow_error("MoE routing scratch overflow");
        const auto slots=n*used;
        std::vector<float> scores(expert_count),weights(slots),routed(slots*width);
        std::vector<std::size_t> ids(expert_count),selected(slots);
        {TraceScope route_scope(trace,TraceOp::MoeRoutingNested);
        for(std::size_t t=0;t<n;++t) {
            l.router->multiply(input+t*width,scores.data());
            float maximum=-std::numeric_limits<float>::infinity();
            for(float value:scores){if(!std::isfinite(value))throw std::runtime_error("non-finite expert logits");maximum=std::max(maximum,value);}
            double denom=0;for(float& value:scores){value=std::exp(value-maximum);denom+=value;}
            for(float& value:scores)value*=float(1.0/denom);
            std::iota(ids.begin(),ids.end(),0);
            std::sort(ids.begin(),ids.end(),[&](auto a,auto b){return scores[a]>scores[b];});
            double total=0;for(std::size_t k=0;k<used;++k)total+=scores[ids[k]];
            const float selected_sum=std::max(float(total),6.103515625e-5f);
            for(std::size_t k=0;k<used;++k){const auto slot=t*used+k;selected[slot]=ids[k];weights[slot]=scores[ids[k]]/selected_sum;}
        }
        }
        if(route_observer)route_observer(route_observer_user,layer,selected.data(),n,used);
        if(route_weight_observer)route_weight_observer(route_weight_observer_user,layer,weights.data(),n,used);
        // Diagnostic-only occupancy; this is recorded by the submitting thread
        // before dispatch and does not change routing or worker ordering.
        if(trace) {
            std::vector<std::size_t> occupancy(expert_count,0);
            for(auto e:selected)++occupancy[e];
            trace->moe_routed_slots+=slots;
            for(auto count:occupancy)if(count)++trace->moe_expert_batch_histogram[std::min<std::size_t>(count,5)-1];
        }
        // Each routed slot belongs to exactly one expert, so workers write
        // disjoint output slices. Accumulation below remains in routing order.
        // Private scratch is per worker invocation; no nested pool dispatch.
        std::vector<std::size_t> order(expert_count);std::iota(order.begin(),order.end(),0);
        auto work=[&](std::size_t begin,std::size_t end,std::vector<float>& local_in,
                      std::vector<std::size_t>& local_slots,std::vector<float>& gate,
                      std::vector<float>& up,std::vector<float>& expert_out,std::uint64_t& compute_ns) {
            auto timed=[&](auto&& fn){if(!trace){fn();return;}auto start=std::chrono::steady_clock::now();fn();compute_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();};
            for(std::size_t ei=begin;ei<end;++ei) {
                const auto e=order[ei];local_slots.clear();
                for(std::size_t t=0;t<n;++t)for(std::size_t k=0;k<used;++k) {
                    const auto slot=t*used+k;if(selected[slot]!=e)continue;
                    std::copy_n(input+t*width,width,local_in.data()+local_slots.size()*width);local_slots.push_back(slot);
                }
                const auto count=local_slots.size();if(!count)continue;
                gate.resize(count*hidden);up.resize(count*hidden);expert_out.resize(count*width);
                // Per-worker packs avoid shared scratch and avoid touching the
                // submitter-owned trace sink from concurrent expert workers.
                const bool try_packed=ggml_q8_activations && !expert_split_hidden &&
                    l.gate.supports_q8_activations() && l.up.supports_q8_activations() && l.down.supports_q8_activations();
                Packed input_pack;
                if(try_packed)timed([&]{input_pack=pack_if(pack_need(l.gate)|pack_need(l.up),local_in.data(),count,width,false);});
                const auto* gate_pack=input_pack.for_matrix(l.gate);const auto* up_pack=input_pack.for_matrix(l.up);
                if(try_packed && gate_pack && up_pack) {
                    timed([&]{l.gate.multiply_q8_rows(gate_pack,gate.data(),count,e*hidden,hidden);});
                    timed([&]{l.up.multiply_q8_rows(up_pack,up.data(),count,e*hidden,hidden);});
                    silu_multiply(gate.data(),up.data(),gate.data(),count*hidden);
                    Packed down_pack;timed([&]{down_pack=pack_if(pack_need(l.down),gate.data(),count,hidden,false);});
                    if(const auto* packed=down_pack.for_matrix(l.down))timed([&]{l.down.multiply_q8_rows(packed,expert_out.data(),count,e*width,width);});
                    else timed([&]{l.down.multiply_batch_rows(gate.data(),expert_out.data(),count,e*width,width);});
                } else if(expert_split_hidden)timed([&]{project_split_expert(l,local_in.data(),expert_out.data(),count,e);});
                else {timed([&]{l.gate.multiply_batch_rows(local_in.data(),gate.data(),count,e*hidden,hidden);});
                timed([&]{l.up.multiply_batch_rows(local_in.data(),up.data(),count,e*hidden,hidden);});
                silu_multiply(gate.data(),up.data(),gate.data(),count*hidden);
                timed([&]{l.down.multiply_batch_rows(gate.data(),expert_out.data(),count,e*width,width);});}
                for(std::size_t j=0;j<count;++j)for(std::size_t i=0;i<width;++i)
                    routed[local_slots[j]*width+i]=weights[local_slots[j]]*expert_out[j*width+i];
            }
        };
        std::vector<std::uint64_t> compute_times(pool && pool->size()>1 && expert_count>=8 && used>=4 ? pool->size() : 1,0);
        if(pool && pool->size()>1 && expert_count>=8 && used>=4) {
            // Balance routed expert work instead of assigning contiguous expert
            // IDs, which can be heavily skewed for a small stream batch.
            std::vector<std::size_t> counts(expert_count,0);
            for(auto e:selected)++counts[e];
            std::sort(order.begin(),order.end(),[&](auto a,auto b){return counts[a]>counts[b];});
            // Workers pull remaining nonempty experts dynamically. Every
            // expert writes distinct routed slots, so only assignment order
            // changes; the final token accumulation order stays unchanged.
            const auto active=std::count_if(order.begin(),order.end(),[&](auto e){return counts[e]!=0;});
            std::atomic<std::size_t> next{0};
            if(moe_stats.limit_bytes){
                if(moe_workers.size()!=pool->size()) {std::vector<MoeWorkerScratch>().swap(moe_workers);moe_workers.resize(pool->size());moe_stats.retained_bytes=0;}
                if(moe_stats.retained_bytes)++moe_stats.reused_calls;
                try {
                    pool->run(pool->size(),[&](std::size_t begin,std::size_t end){
                        for(auto i=begin;i<end;++i){auto& s=moe_workers[i];s.in.resize(n*width);
                            for(;;){const auto pos=next.fetch_add(1,std::memory_order_relaxed);
                                if(pos>=std::size_t(active))break;
                                work(pos,pos+1,s.in,s.slots,s.gate,s.up,s.out,compute_times[i]);}}
                    });
                }catch(...){reconcile_moe_scratch();throw;}
                reconcile_moe_scratch();
            } else pool->run(pool->size(),[&](std::size_t begin,std::size_t end){
                std::vector<float> local_in(n*width),gate,up,expert_out;
                std::vector<std::size_t> local_slots;
                for(auto i=begin;i<end;++i)for(;;){
                    const auto pos=next.fetch_add(1,std::memory_order_relaxed);
                    if(pos>=std::size_t(active))break;
                    work(pos,pos+1,local_in,local_slots,gate,up,expert_out,compute_times[i]);
                }
            });
        } else {
            std::vector<float> local_in(n*width);std::vector<std::size_t> local_slots;
            work(0,expert_count,local_in,local_slots,moe_gate,moe_up,moe_out,compute_times[0]);
        }
        if(trace){
            auto& critical=trace->entries[static_cast<std::size_t>(TraceOp::MoeExpertCriticalNested)];
            auto& sum=trace->entries[static_cast<std::size_t>(TraceOp::MoeExpertWorkerSumNested)];
            ++critical.calls;++sum.calls;critical.nanoseconds+=*std::max_element(compute_times.begin(),compute_times.end());
            sum.nanoseconds+=std::accumulate(compute_times.begin(),compute_times.end(),std::uint64_t(0));
        }
        for(std::size_t t=0;t<n;++t)for(std::size_t i=0;i<width;++i){
            float sum=routed[(t*used)*width+i];
            for(std::size_t k=1;k<used;++k)sum+=routed[(t*used+k)*width+i];
            output[t*width+i]=sum;
        }
    }
    void observe_prefill(const char* name,std::size_t layer,const float* data,std::size_t width,std::size_t n) const {
        if(observer) observe(name,layer,observe_all_prefill?data:data+(n-1)*width,observe_all_prefill?n*width:width);
    }
    // Layer-major prefill makes independent token projections available as a batch;
    // attention still executes causally against the existing per-layer KV cache.
    // Shared prefill entry: restore the default-sequence prefix cache (if
    // enabled and applicable), then run the normal prefill over the suffix.
    // Single-token prefills go straight to step (no cache).
    std::vector<float> prefill_cached(const std::vector<std::int32_t>& tokens,bool want_logits,bool all_logits) {
        if (tokens.size() == 1) return step(tokens[0], want_logits);
        std::vector<std::int32_t> remaining(tokens.begin(), tokens.end());
        // The all-logits path needs every position, including restored prefix
        // positions, whose logits were not retained by the cache. Never restore
        // there; the full batch is the honest fallback.
        if (prefix_cache_enabled_ && !all_logits) {
            auto restored = prefix_cache_restore(tokens, remaining);
            if (restored == std::numeric_limits<std::size_t>::max()) remaining.assign(tokens.begin(), tokens.end());
        }
        auto logits = prefill_batch(remaining, want_logits, all_logits);
        prefix_cache_commit(tokens);
        return logits;
    }
    std::vector<float> prefill_batch(const std::vector<std::int32_t>& tokens,bool want_logits,bool all_logits=false) {
        const auto n=tokens.size(), start=pos;
        if(n>std::numeric_limits<std::size_t>::max()/std::max({width,hidden,q_width,kv_width}))
            throw std::overflow_error("prefill scratch dimensions overflow");
        auto& [x,norm,q,k,v,attn,proj,gate,up,down,kv_k,kv_v,scores]=scratch;
        { TraceScope scope(trace,TraceOp::Scratch);
          x.resize(n*width);norm.resize(n*width);q.resize(n*q_width);k.resize(n*kv_width);v.resize(n*kv_width);
          attn.resize(n*q_width);proj.resize(n*width);gate.resize(n*hidden);up.resize(n*hidden);down.resize(n*width); }
        if(head_dim>(std::numeric_limits<std::size_t>::max()-40)/4 || start+n>std::numeric_limits<std::size_t>::max()-head_dim)
            throw std::overflow_error("attention scratch overflow");
        std::vector<float> logits;
        if(all_logits && n>std::numeric_limits<std::size_t>::max()/vocab)throw std::overflow_error("prefill logits dimensions overflow");
        { TraceScope scope(trace,TraceOp::Scratch); scores.resize((windowed_window ? prefill_attention!=PrefillAttention::Strided : prefill_attention==PrefillAttention::TiledOnline) ? 4*(head_dim+2)+32 : start+n+head_dim); logits.resize(want_logits?(all_logits?n*vocab:vocab):0); }
        const float* angles;
        { TraceScope scope(trace,TraceOp::Rope); angles=rope_for(start,n); }
        try {
            { TraceScope scope(trace,TraceOp::Embed); for(std::size_t t=0;t<n;++t) embedding->row(tokens[t],x.data()+t*width); }
            for(std::size_t li=0;li<layers.size();++li) { auto& l=layers[li];
                { TraceScope scope(trace,TraceOp::Norm); for(std::size_t t=0;t<n;++t) rms_norm_ggml(x.data()+t*width,l.anorm.data(),norm.data()+t*width,width,epsilon); }
                observe_prefill("attn_norm",li,norm.data(),width,n);
                auto norm_q8=pack_if(pack_need(l.q) | pack_need(l.k) | pack_need(l.v),norm.data(),n,width);
                const auto* aq=&norm_q8;
                if(short_prefill_parallel && fused_qkv && pool && pool->size()==2 && n==8) {
                    TraceScope scope(trace,TraceOp::QkvFused,(l.q.byte_size()+l.k.byte_size()+l.v.byte_size())*n);
                    auto work=[&](const Matrix& m,float* dst){
                        const auto* packed=aq->for_matrix(m);
                        if(packed)m.multiply_q8(packed,dst,n);
                        else if(q8_activations)for(std::size_t j=0;j<n;++j)m.multiply(norm.data()+j*width,dst+j*m.rows());
                        else m.multiply_batch(norm.data(),dst,n,BatchConversion::Default);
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
                            else m.multiply_batch(norm.data()+start*width,dst+start*m.rows(),count,BatchConversion::Default);
                        };work(l.q,q.data());work(l.k,k.data());work(l.v,v.data());
                    }});
                } else {
                    { TraceScope scope(trace,TraceOp::Query,l.q.byte_size()*n); project_batch(l.q,norm.data(),q.data(),n,aq); }
                    { TraceScope scope(trace,TraceOp::Key,l.k.byte_size()*n); project_batch(l.k,norm.data(),k.data(),n,aq); }
                    { TraceScope scope(trace,TraceOp::Value,l.v.byte_size()*n); project_batch(l.v,norm.data(),v.data(),n,aq); }
                }
                { TraceScope scope(trace,TraceOp::Attention);
                  for(std::size_t t=0;t<n;++t) {
                    auto* qt=q.data()+t*q_width; auto* kt=k.data()+t*kv_width;
                    prepare_qk(l,qt,kt,angles+t*head_dim);
                    if(!l.cache.append(kt,v.data()+t*kv_width)) throw std::runtime_error("KV cache append failed");
                  }
                  observe_prefill("Qcur",li,q.data(),q_width,n);
                  observe_prefill("Kcur",li,k.data(),kv_width,n);
                  observe_prefill("Vcur",li,v.data(),kv_width,n);
                  // TurboQ4: dequantize the per-head slice into scratch (live
                  // view, never persistent) and read from it. The packed cache
                  // is the persistent state; no full FP32 view is retained.
                  const bool tq4 = l.cache.precision() == KVPrecision::TurboQ4;
                  if (!tq4 && !windowed_window && prefill_attention==PrefillAttention::Strided && heads > kv_heads) {
                      const std::size_t group = heads / kv_heads;
                      std::vector<double> gqa_scores(group * (start + n + head_dim));
                      for(std::size_t t=0;t<n;++t) {
                          if(!attention_gqa_head_blocked(q.data()+t*q_width, l.cache.keys(), l.cache.values(),
                              attn.data()+t*q_width, gqa_scores.data(), start+t+1, heads, kv_heads, head_dim, q_width, kv_width))
                              throw std::runtime_error("invalid GQA head-blocked attention");
                      }
                  } else {
                  if (tq4) {
                      const auto view_len = start + n;
                      kv_k.resize(view_len * head_dim); kv_v.resize(view_len * head_dim);
                  }
                  std::size_t last_kh = std::numeric_limits<std::size_t>::max();
                  for(std::size_t h=0;h<heads;++h) {
                    const auto kh=h/(heads/kv_heads);
                    const float* keys = l.cache.keys() + (tq4 ? 0 : kh * head_dim);
                    const float* values = l.cache.values() + (tq4 ? 0 : kh * head_dim);
                    const auto kv_stride = tq4 ? head_dim : kv_width;
                    if (tq4 && kh != last_kh) {
                        if(!l.cache.dequantize_head_range(kh, 0, start + n, kv_k.data())) throw std::runtime_error("invalid packed attention (keys)");
                        if(!l.cache.dequantize_value_head_range(kh, 0, start + n, kv_v.data())) throw std::runtime_error("invalid packed attention (values)");
                        last_kh = kh;
                    }
                    if (tq4) { keys = kv_k.data(); values = kv_v.data(); }
                    if(windowed_window) {
                        if(prefill_attention==PrefillAttention::Strided) {
                            for(std::size_t t=0;t<n;++t) {
                                if(!attention_windowed(q.data()+t*q_width+h*head_dim,keys,values,
                                    attn.data()+t*q_width+h*head_dim,scores.data(),start+t+1,windowed_sinks,windowed_window,head_dim,kv_stride)) throw std::runtime_error("invalid windowed sink attention");
                            }
                        } else {
                            if(!attention_windowed_causal(q.data()+h*head_dim,keys,values,
                                attn.data()+h*head_dim,scores.data(),n,start,windowed_sinks,windowed_window,head_dim,q_width,kv_stride)) throw std::runtime_error("invalid windowed sink attention");
                        }
                    } else if(prefill_attention==PrefillAttention::TiledOnline) {
                        if(!attention_tiled_causal(q.data()+h*head_dim,keys,values,
                            attn.data()+h*head_dim,scores.data(),n,start,head_dim,q_width,kv_stride)) throw std::runtime_error("invalid tiled attention");
                    } else for(std::size_t t=0;t<n;++t) {
                        if(!attention_strided(q.data()+t*q_width+h*head_dim,keys,values,
                            attn.data()+t*q_width+h*head_dim,scores.data(),start+t+1,head_dim,kv_stride)) throw std::runtime_error("invalid attention");
                    }
                  }
                  }
                }
                auto out_q8=pack_if(pack_need(l.o),attn.data(),n,q_width);
                { TraceScope scope(trace,TraceOp::AttnOut,l.o.byte_size()*n); project_batch(l.o,attn.data(),proj.data(),n,&out_q8); }
                observe_prefill("attn_out",li,proj.data(),width,n);
                for(std::size_t i=0;i<n*width;++i)x[i]+=proj[i];
                observe_prefill("ffn_inp",li,x.data(),width,n);
                { TraceScope scope(trace,TraceOp::Norm); for(std::size_t t=0;t<n;++t) rms_norm_ggml(x.data()+t*width,l.fnorm.data(),norm.data()+t*width,width,epsilon); }
                observe_prefill("ffn_norm",li,norm.data(),width,n);
                if(l.router) {
                    TraceScope scope(trace,TraceOp::FfnFused,l.gate.byte_size()+l.up.byte_size()+l.down.byte_size());
                    project_moe(l,norm.data(),down.data(),n,li);
                    observe_prefill("ffn_moe_out",li,down.data(),width,n);
                } else {
                auto ffn_q8=pack_if(pack_need(l.gate) | pack_need(l.up),norm.data(),n,width);
                const auto* fq=&ffn_q8;
                if(fused_ffn || (auto_fused_ffn && !qwen3moe && !q8_activations && n>=16 && pool && pool->size()==2)) {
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
                }
                for(std::size_t i=0;i<n*width;++i)x[i]+=down[i];
                observe_prefill("l_out",li,x.data(),width,n);
            }
            if(want_logits) {
                const auto count=all_logits?n:1;
                { TraceScope scope(trace,TraceOp::Norm); for(std::size_t t=0;t<count;++t)rms_norm_ggml(x.data()+(all_logits?t:n-1)*width,output_norm.data(),norm.data()+t*width,width,epsilon); }
                observe("result_norm",std::size_t(-1),norm.data(),count*width);
                { TraceScope scope(trace,TraceOp::Head,(output?*output:*embedding).byte_size()); project_head(norm.data(),logits,count); }
                observe("result_output",std::size_t(-1),logits.data(),logits.size());
                for(auto val:logits)if(!std::isfinite(val))throw std::runtime_error("non-finite logits");
            }
        } catch(...) { for(auto& l:layers) if(l.cache.size()>start) l.cache.rewind(start); throw; }
        pos+=n; return logits;
    }
    // Layer-major decode across unrelated sequences. Matrix projections are
    // batched, but each attention operation reads and appends only its own KV.
    std::vector<std::vector<float>> continuous_decode(const std::vector<SequenceToken>& batch) {
        const auto n=batch.size();
        if(!n)throw std::invalid_argument("empty continuous batch");
        if(n>std::numeric_limits<std::size_t>::max()/std::max({width,hidden,q_width,kv_width,vocab}))
            throw std::overflow_error("continuous batch dimensions overflow");
        std::vector<Sequence*> seq;seq.reserve(n);std::vector<std::size_t> rowpos;rowpos.reserve(n);
        std::vector<Sequence*> unique;std::vector<std::size_t> counts;
        std::unordered_set<std::uint64_t> seen;std::size_t maxpos=0;
        for(const auto& item:batch) {
            auto it=sequences.find(item.sequence_id);if(it==sequences.end())throw std::out_of_range("unknown sequence");
            if(seen.insert(item.sequence_id).second){unique.push_back(&it->second);counts.push_back(0);}
            else if(unique.back()!=&it->second)throw std::invalid_argument("noncontiguous sequence in batch");
            auto& count=counts.back();
            if(item.token<0 || std::size_t(item.token)>=vocab || count>=context-it->second.position)throw std::out_of_range("token or sequence context out of range");
            auto position=it->second.position+count++;seq.push_back(&it->second);rowpos.push_back(position);maxpos=std::max(maxpos,position);
        }
        if(maxpos>std::numeric_limits<std::size_t>::max()-1-head_dim)throw std::overflow_error("attention scratch overflow");
        auto& [x,norm,q,k,v,attn,proj,gate,up,down,kv_k,kv_v,scores]=scratch;
        x.resize(n*width);norm.resize(n*width);q.resize(n*q_width);k.resize(n*kv_width);v.resize(n*kv_width);
        attn.resize(n*q_width);proj.resize(n*width);gate.resize(n*hidden);up.resize(n*hidden);down.resize(n*width);
        scores.resize(maxpos+1+head_dim);
        auto& flat_logits=continuous_logits;
        const auto& output_head=(output?*output:*embedding);
        const bool direct_head=n==4 && !observer && !q8_activations && !head_screen_ && output_head.type()==8 &&
            output_head.q8_fp32_rows8_bytes()!=0 && cpu_features().avx2 && cpu_features().fma && cpu_features().f16c;
        if(!direct_head)flat_logits.resize(n*vocab);
        std::vector<std::vector<float>> result(n,std::vector<float>(vocab));
        const float* angles=rope_for(0,maxpos+1);
        try {
            {TraceScope scope(trace,TraceOp::Embed);for(std::size_t t=0;t<n;++t)embedding->row(batch[t].token,x.data()+t*width);}
            for(std::size_t li=0;li<layers.size();++li) {
                auto& l=layers[li];
                {TraceScope scope(trace,TraceOp::Norm);for(std::size_t t=0;t<n;++t)rms_norm_ggml(x.data()+t*width,l.anorm.data(),norm.data()+t*width,width,epsilon);}
                observe("attn_norm",li,norm.data(),n*width);
                auto packed=pack_if(pack_need(l.q)|pack_need(l.k)|pack_need(l.v),norm.data(),n,width);
                {TraceScope scope(trace,TraceOp::Query,l.q.byte_size()*n);project_batch(l.q,norm.data(),q.data(),n,&packed);}
                {TraceScope scope(trace,TraceOp::Key,l.k.byte_size()*n);project_batch(l.k,norm.data(),k.data(),n,&packed);}
                {TraceScope scope(trace,TraceOp::Value,l.v.byte_size()*n);project_batch(l.v,norm.data(),v.data(),n,&packed);}
                {TraceScope scope(trace,TraceOp::Attention);
                 for(std::size_t t=0;t<n;++t) {
                    const auto* a=angles+rowpos[t]*head_dim;
                    prepare_qk(l,q.data()+t*q_width,k.data()+t*kv_width,a);
                    auto& cache=seq[t]->caches[li];
                    if(cache.size()!=rowpos[t] || !cache.append(k.data()+t*kv_width,v.data()+t*kv_width))throw std::runtime_error("sequence KV append failed");
                    const bool tq4 = cache.precision() == KVPrecision::TurboQ4;
                    if (tq4) {
                        if (windowed_window) {
                            kv_k.resize((windowed_sinks + windowed_window) * head_dim);
                            kv_v.resize((windowed_sinks + windowed_window) * head_dim);
                        } else {
                            kv_k.resize(128 * head_dim); kv_v.resize(128 * head_dim);
                        }
                    }
                    for(std::size_t h=0;h<heads;++h) {
                        const auto kh=h/(heads/kv_heads);
                        const bool ok = tq4
                            ? (windowed_window
                                ? attention_windowed_packed(q.data()+t*q_width+h*head_dim, cache, kh,
                                    attn.data()+t*q_width+h*head_dim, scores.data(), rowpos[t]+1,
                                    windowed_sinks, windowed_window, kv_k.data(), kv_v.data(),
                                    v_prune_margin > 0.f, v_prune_margin)
                                : attention_strided_packed(q.data()+t*q_width+h*head_dim, cache, kh,
                                    attn.data()+t*q_width+h*head_dim, scores.data(), rowpos[t]+1,
                                    128, kv_k.data(), kv_v.data()))
                            : (windowed_window
                                ? attention_windowed(q.data()+t*q_width+h*head_dim,cache.keys()+kh*head_dim,cache.values()+kh*head_dim,
                                    attn.data()+t*q_width+h*head_dim,scores.data(),rowpos[t]+1,windowed_sinks,windowed_window,head_dim,kv_width,
                                    v_prune_margin>0.f,v_prune_margin)
                                : attention_strided(q.data()+t*q_width+h*head_dim,cache.keys()+kh*head_dim,cache.values()+kh*head_dim,
                                    attn.data()+t*q_width+h*head_dim,scores.data(),rowpos[t]+1,head_dim,kv_width));
                        if(!ok)throw std::runtime_error("invalid sequence attention");
                    }
                 }}
                observe("Qcur",li,q.data(),n*q_width);observe("Kcur",li,k.data(),n*kv_width);observe("Vcur",li,v.data(),n*kv_width);
                auto outpack=pack_if(pack_need(l.o),attn.data(),n,q_width);
                {TraceScope scope(trace,TraceOp::AttnOut,l.o.byte_size()*n);project_batch(l.o,attn.data(),proj.data(),n,&outpack);}
                observe("attn_out",li,proj.data(),n*width);
                for(std::size_t i=0;i<n*width;++i)x[i]+=proj[i];
                observe("ffn_inp",li,x.data(),n*width);
                {TraceScope scope(trace,TraceOp::Norm);for(std::size_t t=0;t<n;++t)rms_norm_ggml(x.data()+t*width,l.fnorm.data(),norm.data()+t*width,width,epsilon);}
                observe("ffn_norm",li,norm.data(),n*width);
                if(l.router) {
                    TraceScope scope(trace,TraceOp::FfnFused,l.gate.byte_size()+l.up.byte_size()+l.down.byte_size());
                    project_moe(l,norm.data(),down.data(),n,li);observe("ffn_moe_out",li,down.data(),n*width);
                } else {
                    auto fp=pack_if(pack_need(l.gate)|pack_need(l.up),norm.data(),n,width);
                    // One four-token tile otherwise leaves the second worker idle.
                    // Call the matrix kernels directly: project_batch may itself
                    // dispatch to this non-reentrant pool. The caller measures the
                    // combined wall time; workers do not update Trace.
                    if(n==4 && pool && pool->size()==2 && l.gate.rows()<8192 && l.up.rows()<8192) {
                        TraceScope scope(trace,TraceOp::FfnFused,l.gate.byte_size()+l.up.byte_size());
                        pool->run(2,[&](std::size_t a,std::size_t b){for(auto i=a;i<b;++i){
                            const auto& matrix=i==0?l.gate:l.up;auto* dst=i==0?gate.data():up.data();
                            const auto* packed=fp.for_matrix(matrix);
                            if(packed && matrix.supports_q8_activations())matrix.multiply_q8(packed,dst,n);
                            else if(q8_activations)for(std::size_t t=0;t<n;++t)matrix.multiply(norm.data()+t*width,dst+t*matrix.rows());
                            else matrix.multiply_batch(norm.data(),dst,n,BatchConversion::Default);
                        }});
                    } else {
                        {TraceScope scope(trace,TraceOp::Gate,l.gate.byte_size()*n);project_batch(l.gate,norm.data(),gate.data(),n,&fp);}
                        {TraceScope scope(trace,TraceOp::Up,l.up.byte_size()*n);project_batch(l.up,norm.data(),up.data(),n,&fp);}
                    }
                    observe("ffn_gate",li,gate.data(),n*hidden);observe("ffn_up",li,up.data(),n*hidden);
                    silu_multiply(gate.data(),up.data(),gate.data(),n*hidden);observe("ffn_swiglu",li,gate.data(),n*hidden);
                    auto dp=pack_if(pack_need(l.down),gate.data(),n,hidden);
                    {TraceScope scope(trace,TraceOp::Down,l.down.byte_size()*n);project_batch(l.down,gate.data(),down.data(),n,&dp);}
                    observe("ffn_down",li,down.data(),n*width);
                }
                for(std::size_t i=0;i<n*width;++i)x[i]+=down[i];
                observe("l_out",li,x.data(),n*width);
            }
            {TraceScope scope(trace,TraceOp::Norm);for(std::size_t t=0;t<n;++t)rms_norm_ggml(x.data()+t*width,output_norm.data(),norm.data()+t*width,width,epsilon);}
            observe("result_norm",std::size_t(-1),norm.data(),n*width);
            const auto& head=(output?*output:*embedding);
            {TraceScope scope(trace,TraceOp::Head,head.byte_size()*n);
             if(direct_head){
                auto work=[&](std::size_t a,std::size_t b){const auto first=a*8,last=std::min(vocab,b*8);
                    float* out[4]={result[0].data()+first,result[1].data()+first,result[2].data()+first,result[3].data()+first};
                    if(!head.multiply_batch4_q8_packed_rows_scattered(norm.data(),out,first,last-first))throw std::runtime_error("packed Q8 batch unavailable");};
                const auto groups=vocab/8+(vocab%8!=0);
                if(pool && pool->size()>1)pool->run(groups,work);else work(0,groups);
             }else project_head(norm.data(),flat_logits,n);
            }
            if(!direct_head)observe("result_output",std::size_t(-1),flat_logits.data(),n*vocab);
            for(std::size_t t=0;t<n;++t) {
                const auto* source=direct_head?result[t].data():flat_logits.data()+t*vocab;
                if(!finite_logits(source,vocab))throw std::runtime_error("non-finite logits");
                if(!direct_head)std::memcpy(result[t].data(),source,vocab*sizeof(float));
            }
        } catch(...) {
            for(auto* state:unique)for(auto& cache:state->caches)if(cache.size()>state->position)cache.rewind(state->position);
            throw;
        }
        for(std::size_t i=0;i<unique.size();++i)unique[i]->position+=counts[i];
        return result;
    }
    std::vector<float> step(std::int32_t token,bool want_logits=true) {
        if(token<0 || std::size_t(token)>=vocab || pos>=context) throw std::out_of_range("token or context out of range");
        auto& [x,norm,q,k,v,attn,proj,gate,up,down,kv_k,kv_v,scores]=scratch;
        std::vector<float> logits;
        { TraceScope scope(trace,TraceOp::Scratch); x.resize(width);norm.resize(width);q.resize(q_width);k.resize(kv_width);v.resize(kv_width);attn.resize(q_width);proj.resize(width);gate.resize(hidden);up.resize(hidden);down.resize(width);if(want_logits) logits.resize(vocab); }
        if(pos+1>std::numeric_limits<std::size_t>::max()-head_dim) throw std::overflow_error("attention scratch overflow");
        { TraceScope scope(trace,TraceOp::Scratch); scores.resize(pos+1+head_dim); }
        const float* angles;
        { TraceScope scope(trace,TraceOp::Rope); angles=rope_for(pos,1); }
        { TraceScope scope(trace,TraceOp::Embed); embedding->row(token,x.data()); }
        try {
            for(std::size_t li=0;li<layers.size();++li) { auto& l=layers[li];
                { TraceScope scope(trace,TraceOp::Norm); rms_norm_ggml(x.data(),l.anorm.data(),norm.data(),width,epsilon); }
                observe("attn_norm",li,norm.data(),width);
                auto norm_q8=pack_if(pack_need(l.q) | pack_need(l.k) | pack_need(l.v),norm.data(),1,width);
                const auto* aq=&norm_q8;
                { TraceScope scope(trace,TraceOp::Query,l.q.byte_size()); project(l.q,norm.data(),q.data(),aq); }
                { TraceScope scope(trace,TraceOp::Key,l.k.byte_size()); project(l.k,norm.data(),k.data(),aq); }
                { TraceScope scope(trace,TraceOp::Value,l.v.byte_size()); project(l.v,norm.data(),v.data(),aq); }
                prepare_qk(l,q.data(),k.data(),angles);
                observe("Qcur",li,q.data(),q_width);observe("Kcur",li,k.data(),kv_width);observe("Vcur",li,v.data(),kv_width);
                if(!l.cache.append(k.data(),v.data())) throw std::runtime_error("KV cache append failed");
                { TraceScope scope(trace,TraceOp::Attention);
                const bool tq4 = l.cache.precision() == KVPrecision::TurboQ4;
                if (tq4) {
                    if (split_history_attention && pool && pool->size() > 1 && !windowed_window) {
                        // split-history path: dequantize the full head slice
                        // into scratch, never into persistent engine memory.
                        kv_k.resize((pos + 1) * head_dim); kv_v.resize((pos + 1) * head_dim);
                    } else if (windowed_window) {
                        kv_k.resize((windowed_sinks + windowed_window) * head_dim);
                        kv_v.resize((windowed_sinks + windowed_window) * head_dim);
                    } else {
                        kv_k.resize(128 * head_dim); kv_v.resize(128 * head_dim);
                    }
                }
                for(std::size_t h=0;h<heads;++h) {
                    auto kh=h/(heads/kv_heads);
                    const bool ok = tq4
                        ? (windowed_window
                            ? attention_windowed_packed(q.data()+h*head_dim,l.cache,kh,attn.data()+h*head_dim,scores.data(),pos+1,windowed_sinks,windowed_window,kv_k.data(),kv_v.data(),v_prune_margin>0.f,v_prune_margin)
                            : (split_history_attention && pool && pool->size()>1
                                ? l.cache.dequantize_head_range(kh, 0, pos + 1, kv_k.data()) &&
                                  l.cache.dequantize_value_head_range(kh, 0, pos + 1, kv_v.data()) &&
                                  attention_split_history(q.data()+h*head_dim,kv_k.data(),kv_v.data(),attn.data()+h*head_dim,pos+1,head_dim,head_dim,*pool)
                                : attention_strided_packed(q.data()+h*head_dim,l.cache,kh,attn.data()+h*head_dim,scores.data(),pos+1,128,kv_k.data(),kv_v.data())))
                        : (windowed_window
                            ? attention_windowed(q.data()+h*head_dim,l.cache.keys()+kh*head_dim,l.cache.values()+kh*head_dim,attn.data()+h*head_dim,scores.data(),pos+1,windowed_sinks,windowed_window,head_dim,kv_width,v_prune_margin>0.f,v_prune_margin)
                            : (split_history_attention && pool && pool->size()>1
                                ? attention_split_history(q.data()+h*head_dim,l.cache.keys()+kh*head_dim,l.cache.values()+kh*head_dim,attn.data()+h*head_dim,pos+1,head_dim,kv_width,*pool)
                                : attention_strided(q.data()+h*head_dim,l.cache.keys()+kh*head_dim,l.cache.values()+kh*head_dim,attn.data()+h*head_dim,scores.data(),pos+1,head_dim,kv_width)));
                    if(!ok)throw std::runtime_error("invalid attention");
                }
                }
                auto out_q8=pack_if(pack_need(l.o),attn.data(),1,q_width);
                { TraceScope scope(trace,TraceOp::AttnOut,l.o.byte_size()); project(l.o,attn.data(),proj.data(),&out_q8); }
                observe("attn_out",li,proj.data(),width);
                for(std::size_t i=0;i<width;++i) x[i]+=proj[i];
                observe("ffn_inp",li,x.data(),width);
                { TraceScope scope(trace,TraceOp::Norm); rms_norm_ggml(x.data(),l.fnorm.data(),norm.data(),width,epsilon); }
                observe("ffn_norm",li,norm.data(),width);
                if(l.router) {
                    TraceScope scope(trace,TraceOp::FfnFused,l.gate.byte_size()+l.up.byte_size()+l.down.byte_size());
                    project_moe(l,norm.data(),down.data(),1,li);
                    observe("ffn_moe_out",li,down.data(),width);
                } else {
                auto ffn_q8=pack_if(pack_need(l.gate) | pack_need(l.up),norm.data(),1,width);
                const auto* fq=&ffn_q8;
                if(decode_ffn_parallel && pool && pool->size()>1 && hidden<=std::numeric_limits<std::size_t>::max()/2) {
                    TraceScope scope(trace,TraceOp::FfnFused,l.gate.byte_size()+l.up.byte_size());
                    auto part=[&](const Matrix& m,float* dst,std::size_t first,std::size_t end){if(first==end)return;
                        const auto* packed=fq->for_matrix(m);
                        if(packed)m.multiply_q8_rows(packed,dst+first,1,first,end-first);
                        else m.multiply_rows(norm.data(),dst+first,first,end-first);
                    };
                    pool->run(hidden*2,[&](std::size_t a,std::size_t b){
                        if(a<hidden)part(l.gate,gate.data(),a,std::min(b,hidden));
                        if(b>hidden)part(l.up,up.data(),a>hidden?a-hidden:0,b-hidden);
                    });
                    observe("ffn_gate",li,gate.data(),hidden);observe("ffn_up",li,up.data(),hidden);
                    silu_multiply(gate.data(),up.data(),gate.data(),hidden);
                } else {
                    { TraceScope scope(trace,TraceOp::Gate,l.gate.byte_size());
                      project(l.gate,norm.data(),gate.data(),fq); }
                    { TraceScope scope(trace,TraceOp::Up,l.up.byte_size());
                      project(l.up,norm.data(),up.data(),fq); }
                    observe("ffn_gate",li,gate.data(),hidden);observe("ffn_up",li,up.data(),hidden);
                    silu_multiply(gate.data(),up.data(),gate.data(),hidden);
                }
                observe("ffn_swiglu",li,gate.data(),hidden);
                auto down_q8=pack_if(pack_need(l.down),gate.data(),1,hidden);
                { TraceScope scope(trace,TraceOp::Down,l.down.byte_size()); project(l.down,gate.data(),down.data(),&down_q8); }
                observe("ffn_down",li,down.data(),width);
                }
                for(std::size_t i=0;i<width;++i) x[i]+=down[i];
                observe("l_out",li,x.data(),width);
            }
            if(want_logits) {
                { TraceScope scope(trace,TraceOp::Norm); rms_norm_ggml(x.data(),output_norm.data(),norm.data(),width,epsilon); }
                observe("result_norm",std::size_t(-1),norm.data(),width);
                { TraceScope scope(trace,TraceOp::Head,(output?*output:*embedding).byte_size()); project_head(norm.data(),logits,1); }
                observe("result_output",std::size_t(-1),logits.data(),logits.size());
                for(auto v_:logits) if(!std::isfinite(v_)) throw std::runtime_error("non-finite logits");
            }
        } catch(...) { for(auto& l:layers) if(l.cache.size()>pos) l.cache.rewind(pos); throw; }
        ++pos; return logits;
    }
};
LlamaModel::LlamaModel(const std::string& path,std::size_t context,std::uint64_t limit):impl_(std::make_unique<Impl>(path,context,limit)) {}
LlamaModel::LlamaModel(const std::string& path,std::size_t context,std::uint64_t limit,CpuExpertOffload offload):impl_(std::make_unique<Impl>(path,context,limit,&offload)) {}
ExpertFileCacheStats LlamaModel::expert_cache_stats() const {return impl_->expert_cache?impl_->expert_cache->stats():ExpertFileCacheStats{};}
void LlamaModel::wait_expert_prefetch() {if(impl_->expert_prefetch_job.valid())impl_->expert_prefetch_job.get();}
void LlamaModel::prefetch_moe_experts(std::size_t layer,const std::vector<std::size_t>& ids) {
    if(!impl_->expert_cache || !impl_->expert_count)throw std::logic_error("CPU expert offload is not enabled");
    if(layer>=impl_->layers.size())throw std::out_of_range("invalid expert layer");
    for(auto e:ids)if(e>=impl_->expert_count)throw std::out_of_range("invalid expert id");
    impl_->set_expert_phase(ExpertCachePhase::Decode);auto& l=impl_->layers[layer];
    for(auto e:ids)impl_->hint_expert(l,e);
}

LlamaModel::~LlamaModel()=default;
LlamaModel::LlamaModel(LlamaModel&&) noexcept=default;
LlamaModel& LlamaModel::operator=(LlamaModel&&) noexcept=default;
std::vector<float> LlamaModel::decode(std::int32_t token) { impl_->set_expert_phase(ExpertCachePhase::Decode);return impl_->step(token); }
std::vector<float> LlamaModel::prefill(const std::vector<std::int32_t>& tokens) { return prefill(tokens,true); }
std::vector<float> LlamaModel::prefill(const std::vector<std::int32_t>& tokens,bool want_logits) {
    if(tokens.empty() || tokens.size()>impl_->context-impl_->pos) throw std::invalid_argument("invalid prefill length");
    for(auto token:tokens) if(token<0 || std::size_t(token)>=impl_->vocab) throw std::out_of_range("token out of range");
    impl_->set_expert_phase(ExpertCachePhase::Streaming);
    return impl_->prefill_cached(tokens, want_logits, false);
}
std::vector<float> LlamaModel::prefill_all_logits(const std::vector<std::int32_t>& tokens) {
    if(tokens.empty() || tokens.size()>impl_->context-impl_->pos)throw std::invalid_argument("invalid prefill length");
    for(auto token:tokens)if(token<0 || std::size_t(token)>=impl_->vocab)throw std::out_of_range("token out of range");
    impl_->set_expert_phase(ExpertCachePhase::Streaming);
    return impl_->prefill_cached(tokens,true,true);
}
void LlamaModel::rewind(std::size_t position) {
    if(position>impl_->pos)throw std::out_of_range("rewind exceeds current position");
    for(const auto& l:impl_->layers)if(l.cache.size()!=impl_->pos)throw std::logic_error("inconsistent default KV length");
    for(auto& l:impl_->layers)l.cache.rewind(position);
    impl_->pos=position;
}
void LlamaModel::set_kv_precision(KVPrecision precision) {
    for(auto& l:impl_->layers)if(l.cache.size())throw std::logic_error("cannot change KV precision with committed KV");
    for(auto& kv:impl_->sequences)for(auto& c:kv.second.caches)if(c.size())throw std::logic_error("cannot change KV precision with committed KV");
    impl_->kv_precision_ = precision;
    impl_->prefix_cache_entries.clear();
    impl_->prefix_cache_restore_hits = 0;
    for(auto& l:impl_->layers)l.cache.set_precision(precision);
    for(auto& kv:impl_->sequences)for(auto& c:kv.second.caches)c.set_precision(precision);
}
KVPrecision LlamaModel::kv_precision() const {return impl_->kv_precision_;}
void LlamaModel::set_prefix_cache(bool enabled) {
    if (impl_->prefix_cache_enabled_ == enabled) return;
    impl_->prefix_cache_enabled_ = enabled;
    if (!enabled) { impl_->prefix_cache_entries.clear(); impl_->prefix_cache_restore_hits = 0; }
}
void LlamaModel::clear_prefix_cache() { impl_->prefix_cache_entries.clear(); impl_->prefix_cache_restore_hits = 0; }
std::size_t LlamaModel::prefix_cache_entry_count() const { return impl_->prefix_cache_entries.size(); }
bool LlamaModel::prefix_cache_enabled() const { return impl_->prefix_cache_enabled_; }
std::size_t LlamaModel::prefix_cache_restore_hits() const { return impl_->prefix_cache_restore_hits; }
std::uint64_t LlamaModel::kv_storage_bytes() const {
    std::uint64_t total = 0;
    for (const auto& l : impl_->layers) total += l.cache.storage_bytes();
    return total;
}
void LlamaModel::create_sequence(std::uint64_t id) {
    if(impl_->sequences.count(id))throw std::invalid_argument("sequence already exists");
    impl_->sequences.emplace(std::piecewise_construct,std::forward_as_tuple(id),std::forward_as_tuple(impl_->layers.size(),impl_->kv_width,impl_->context,impl_->kv_precision_,impl_->head_dim));
}
void LlamaModel::remove_sequence(std::uint64_t id) {if(!impl_->sequences.erase(id))throw std::out_of_range("unknown sequence");}
void LlamaModel::reset_sequence(std::uint64_t id) {auto& s=impl_->sequences.at(id);for(auto& c:s.caches)c.reset();s.position=0;}
void LlamaModel::rewind_sequence(std::uint64_t id,std::size_t position) {
    auto& s=impl_->sequences.at(id);
    if(position>s.position)throw std::out_of_range("sequence rewind exceeds current position");
    // Validate all layers before changing anything, even if an internal cache
    // invariant has been violated. rewind itself cannot allocate or throw.
    for(const auto& c:s.caches)if(c.size()!=s.position)throw std::logic_error("inconsistent sequence KV length");
    for(auto& c:s.caches)c.rewind(position);
    s.position=position;
}
std::vector<float> LlamaModel::prefill_sequence_all_logits(std::uint64_t id,const std::vector<std::int32_t>& tokens) {
    auto& state=impl_->sequences.at(id);
    if(tokens.empty() || tokens.size()>impl_->context-state.position)throw std::invalid_argument("invalid sequence prefill length");
    for(auto token:tokens)if(token<0 || std::size_t(token)>=impl_->vocab)throw std::out_of_range("token out of range");
    for(std::size_t i=0;i<impl_->layers.size();++i)
        if(state.caches[i].size()!=state.position || impl_->layers[i].cache.size()!=impl_->pos)throw std::logic_error("inconsistent KV length");
    // Model operations are explicitly non-reentrant. Swaps transfer ownership
    // rather than copy KV, and are noexcept for these vector-backed caches.
    static_assert(std::is_nothrow_swappable<KVCache>::value,"KV cache swap must not throw");
    auto swap_state=[&]() noexcept {
        std::swap(impl_->pos,state.position);
        for(std::size_t i=0;i<impl_->layers.size();++i)std::swap(impl_->layers[i].cache,state.caches[i]);
    };
    swap_state();
    try {auto logits=prefill_all_logits(tokens);swap_state();return logits;}
    catch(...) {swap_state();throw;}
}
std::size_t LlamaModel::sequence_position(std::uint64_t id) const {return impl_->sequences.at(id).position;}
void LlamaModel::copy_sequence_kv(std::uint64_t id,std::size_t layer,std::vector<float>& keys,std::vector<float>& values) const {
    if(&keys==&values)throw std::invalid_argument("KV output vectors must be distinct");
    const auto& state=impl_->sequences.at(id);if(layer>=state.caches.size())throw std::out_of_range("invalid KV layer");
    const auto& c=state.caches[layer];const auto count=c.size()*impl_->kv_width;
    if(!count){keys.clear();values.clear();return;}
    if(c.precision() == KVPrecision::TurboQ4) { if (!c.dequantize_full(keys, values)) throw std::runtime_error("KV dequantize failed"); return; }
    keys.assign(c.keys(),c.keys()+count);values.assign(c.values(),c.values()+count);
}
std::vector<std::vector<float>> LlamaModel::decode_sequences(const std::vector<SequenceToken>& batch) {
    std::unordered_set<std::uint64_t> ids;for(const auto& x:batch)if(!ids.insert(x.sequence_id).second)throw std::invalid_argument("duplicate sequence in batch");
    impl_->set_expert_phase(ExpertCachePhase::Decode);
    return impl_->continuous_decode(batch);
}
std::vector<std::vector<float>> LlamaModel::prefill_sequences_all_logits(const std::vector<SequenceTokens>& batch) {
    if(batch.empty())throw std::invalid_argument("empty sequence batch");
    std::unordered_set<std::uint64_t> ids;std::vector<SequenceToken> flat;
    for(const auto& x:batch){if(x.tokens.empty() || !ids.insert(x.sequence_id).second)throw std::invalid_argument("empty or duplicate sequence chunk");
        if(x.tokens.size()>flat.max_size()-flat.size())throw std::overflow_error("sequence batch too large");
        for(auto token:x.tokens)flat.push_back({x.sequence_id,token});}
    impl_->set_expert_phase(ExpertCachePhase::Streaming);
    return impl_->continuous_decode(flat);
}
void LlamaModel::set_moe_route_observer(MoeRouteObserver observer,void* user) {impl_->route_observer=observer;impl_->route_observer_user=user;}
MoeRouteObserver LlamaModel::moe_route_observer() const {return impl_->route_observer;}
void* LlamaModel::moe_route_observer_user() const {return impl_->route_observer_user;}
void LlamaModel::set_moe_route_weight_observer(MoeRouteWeightObserver observer,void* user) {impl_->route_weight_observer=observer;impl_->route_weight_observer_user=user;}
MoeRouteWeightObserver LlamaModel::moe_route_weight_observer() const {return impl_->route_weight_observer;}
void* LlamaModel::moe_route_weight_observer_user() const {return impl_->route_weight_observer_user;}
std::size_t LlamaModel::moe_expert_count() const {return impl_->expert_count;}
std::size_t LlamaModel::moe_layer_count() const {return impl_->expert_count?impl_->layers.size():0;}
bool LlamaModel::draft_expert_lookahead_enabled() const {return impl_->expert_cache && impl_->draft_lookahead;}
void LlamaModel::set_tensor_observer(TensorObserver observer,void* user) { impl_->observer=observer;impl_->observer_user=user; }
void LlamaModel::set_split_history_attention(bool enabled) { impl_->split_history_attention=enabled; }
void LlamaModel::set_observe_all_prefill_tokens(bool enabled) { impl_->observe_all_prefill=enabled; }
void LlamaModel::copy_kv_cache(std::size_t layer,std::vector<float>& keys,std::vector<float>& values) const {
    if(&keys==&values)throw std::invalid_argument("KV output vectors must be distinct");
    if(layer>=impl_->layers.size())throw std::out_of_range("invalid KV layer");
    const auto& cache=impl_->layers[layer].cache;
    const auto count=cache.size()*impl_->kv_width;
    if(!count){keys.clear();values.clear();return;}
    if(cache.precision() == KVPrecision::TurboQ4) { if (!cache.dequantize_full(keys, values)) throw std::runtime_error("KV dequantize failed"); return; }
    keys.assign(cache.keys(),cache.keys()+count); values.assign(cache.values(),cache.values()+count);
}
void LlamaModel::set_trace(Trace* trace) { impl_->trace=trace; if(impl_->pool) impl_->pool->set_trace(trace); }
void LlamaModel::set_moe_scratch_limit(std::size_t bytes) {
    std::vector<Impl::MoeWorkerScratch>().swap(impl_->moe_workers);impl_->moe_stats={};impl_->moe_stats.limit_bytes=bytes;
}
MoeScratchStats LlamaModel::moe_scratch_stats() const {return impl_->moe_stats;}
void LlamaModel::set_threads(std::size_t threads) { if(!threads || threads>64)throw std::invalid_argument("invalid thread count");
    if(threads==1)impl_->pool.reset();else { impl_->pool=std::make_unique<ThreadPool>(threads); impl_->pool->set_trace(impl_->trace); } }
std::size_t LlamaModel::threads() const { return impl_->pool?impl_->pool->size():1; }
void LlamaModel::set_short_prefill_parallel(bool enabled) { impl_->short_prefill_parallel=enabled; }
void LlamaModel::set_fused_ffn(bool enabled) { impl_->auto_fused_ffn=false;impl_->fused_ffn=enabled; }
void LlamaModel::set_fused_qkv(bool enabled) { impl_->fused_qkv=enabled; }
void LlamaModel::set_decode_ffn_parallel(bool enabled) { impl_->decode_ffn_parallel=enabled; }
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
std::size_t LlamaModel::packed_q8_head_bytes() const {
    const auto& head=(impl_->output?*impl_->output:*impl_->embedding);return head.q8_fp32_rows8_bytes();
}
ActivationPolicy LlamaModel::activation_policy() const {return impl_->ggml_q8_activations?ActivationPolicy::ExperimentalGgmlQ8:impl_->q8_activations?ActivationPolicy::ExperimentalQ8:ActivationPolicy::FP32;}
void LlamaModel::set_q8_activations(bool enabled) { if(impl_->any_position() && (enabled!=impl_->q8_activations || impl_->ggml_q8_activations)) throw std::logic_error("reset before changing activation precision");impl_->q8_activations=enabled;impl_->ggml_q8_activations=false; }
void LlamaModel::set_ggml_q8_head(bool enabled) { if(impl_->any_position() && enabled!=impl_->ggml_q8_head)throw std::logic_error("reset before changing activation precision");impl_->ggml_q8_head=enabled; }
void LlamaModel::set_ggml_q8_activations(bool enabled) {if(impl_->any_position() && (enabled!=impl_->ggml_q8_activations || enabled!=impl_->q8_activations))throw std::logic_error("reset before changing activation precision");impl_->ggml_q8_activations=enabled;impl_->q8_activations=enabled;}
void LlamaModel::set_prefill_attention(PrefillAttention mode) {
    if(mode!=PrefillAttention::Strided && mode!=PrefillAttention::TiledOnline && mode!=PrefillAttention::WindowedSink)
        throw std::invalid_argument("invalid attention mode");
    impl_->prefill_attention=mode;
    if(mode==PrefillAttention::WindowedSink && !impl_->windowed_window) {
        impl_->windowed_window=kDefaultWindowedWindow;
        impl_->windowed_sinks=kDefaultWindowedSinks;
        if(impl_->windowed_window>impl_->context) impl_->windowed_window=impl_->context;
        if(impl_->windowed_sinks>=impl_->windowed_window) impl_->windowed_sinks=impl_->windowed_window-1;
    }
}
void LlamaModel::set_windowed_sink_attention(std::size_t window,std::size_t sinks) {
    if(window==0) {
        if(impl_->any_position()) throw std::logic_error("reset before changing windowed sink attention");
        impl_->windowed_window=0; impl_->windowed_sinks=0; impl_->prefill_attention=PrefillAttention::Strided;
        return;
    }
    if(window>impl_->context || sinks<1 || sinks>=window)
        throw std::invalid_argument("invalid windowed sink attention configuration");
    if(impl_->any_position()) throw std::logic_error("reset before changing windowed sink attention");
    impl_->windowed_window=window; impl_->windowed_sinks=sinks;
    impl_->prefill_attention=PrefillAttention::WindowedSink; // keep prefill and decode consistent
}
void LlamaModel::set_v_prune_margin(float margin) {
    if(!std::isfinite(margin)) throw std::invalid_argument("invalid V-pruning margin");
    if(impl_->any_position() && margin!=impl_->v_prune_margin)
        throw std::logic_error("reset before changing V-pruning margin");
    impl_->v_prune_margin=margin;
}
void LlamaModel::set_moe_top_k_cap(std::size_t cap) {
    if(impl_->any_position() && cap!=impl_->moe_top_k_cap_)
        throw std::logic_error("reset before changing MoE top-k cap");
    impl_->moe_top_k_cap_=cap;
}
std::size_t LlamaModel::moe_top_k_cap() const { return impl_->moe_top_k_cap_; }
void LlamaModel::set_head_screen(bool enabled) {
    if(impl_->any_position() && enabled!=impl_->head_screen_)
        throw std::logic_error("reset before changing head screen");
    impl_->head_screen_=enabled;
}
bool LlamaModel::head_screen_enabled() const { return impl_->head_screen_; }
void LlamaModel::set_head_screen_candidates(std::size_t max_candidates) {
    if(impl_->any_position() && max_candidates!=impl_->head_screen_candidates_)
        throw std::logic_error("reset before changing head screen candidates");
    impl_->head_screen_candidates_=max_candidates;
}
std::size_t LlamaModel::head_screen_candidates() const { return impl_->head_screen_candidates_; }
void LlamaModel::reset() { for(auto& l:impl_->layers) l.cache.reset(); impl_->pos=0; }
std::size_t LlamaModel::position() const { return impl_->pos; }
std::size_t LlamaModel::context_size() const { return impl_->context; }
std::size_t LlamaModel::vocab_size() const { return impl_->vocab; }
}

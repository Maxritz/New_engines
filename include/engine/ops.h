#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::cpu {
// Contiguous scalar FP32 reference operators. Buffers must not overlap unless
// stated. Return false for invalid dimensions/parameters, leaving outputs alone.
bool rms_norm(const float* x, const float* weight, float* out, std::size_t n, float epsilon);
// ggml-compatible FP32-product RMS norm with float mean/scale.
bool rms_norm_ggml(const float* x,const float* weight,float* out,std::size_t n,float epsilon);
// Adjacent-pair RoPE convention: (0,1), (2,3), ...; not NeoX layout.
// In-place operation is supported. No scaling extensions are applied.
bool rope_interleaved(float* x, std::size_t n, std::size_t position, float base);
// Text-only Qwen3.5 IMRoPE: all four position axes are the same.
// Split-half pairs rotate only the first rotary_dims; tail is unchanged.
// No YaRN, per-frequency factors or multimodal positions are applied.
bool rope_qwen35_text(float* x,std::size_t width,std::size_t rotary_dims,
                      std::size_t position,float base,float frequency_scale);
// out may equal gate or up exactly.
void silu_multiply(const float* gate, const float* up, float* out, std::size_t n);
// One query against a contiguous sequence of keys/values [length, width].
// Caller applies any causal masking by providing only the visible prefix.
bool attention(const float* query, const float* keys, const float* values,
               float* out, std::size_t length, std::size_t width);

// Strided token-major cache, with `width` floats at the start of each row.
// `scores` is caller-owned scratch of at least length + width doubles. Buffers must not overlap.
bool attention_strided(const float* query, const float* keys, const float* values,
                       float* out, double* scores, std::size_t length,
                       std::size_t width, std::size_t stride);

// Exact softmax over independent history ranges followed by a stable merge.
// Scratch is internal and bounded by pool size * (width+2). pool is non-reentrant;
// buffers must not overlap. Invalid arguments or non-finite scores return false
// without modifying out. Visible causal/window ranges are selected by the caller.
class ThreadPool;
bool attention_split_history(const float* query,const float* keys,const float* values,
                             float* out,std::size_t length,std::size_t width,
                             std::size_t stride,ThreadPool& pool);

// CPU FlashAttention-style causal online-softmax prefill, query tiles of 4 and
// KV tiles of 32. q/out are token-major, keys/values are cache-token-major.
// query j sees prefix+j+1 keys. Caller supplies 4*(width+2)+32 doubles of
// scratch; buffers must not overlap. Not the GPU FlashAttention-2 kernel.
// Invalid dimensions leave outputs untouched; non-finite scores may leave
// earlier query tiles written. Buffers must contain all addressed elements.
bool attention_tiled_causal(const float* q,const float* keys,const float* values,float* out,
                            double* scratch,std::size_t queries,std::size_t prefix,
                            std::size_t width,std::size_t q_stride,std::size_t kv_stride);

// Windowed attention with pinned sinks: the attended set is sinks [0, sinks)
// plus the rolling window [max(sinks, total - window), total). Keys/values are
// indexed by absolute stream position. RoPE must have been applied at absolute
// stream position before the call. When window >= total this is the exact
// strided causal result. `total` is the number of committed positions.
// Optional score-threshold V-pruning (v_margin > 0): rolling-window tokens below
// the running max by more than v_margin are dropped before softmax; V is accumulated
// only for kept tokens. Sink tokens (< sinks) are pinned and are never pruned. The
// changed denominator is NOT lossless parity.
bool attention_windowed(const float* query,const float* keys,const float* values,
                        float* out,double* scores,std::size_t total,
                        std::size_t sinks,std::size_t window,
                        std::size_t width,std::size_t stride,
                        bool v_prune = false,double v_margin = 0.0);

// Tiled causal variant for prefill (query tiles of 4, KV tiles of 32). Query j
// at position prefix+j attends over sinks + its rolling window; k-blocks fully
// below every query's rolling window floor are skipped. Caller supplies
// 4*(width+2)+32 doubles of scratch; buffers must not overlap. Validating the
// arguments and non-finite scores leave earlier query tiles written, like the
// TiledOnline path.
bool attention_windowed_causal(const float* q,const float* keys,const float* values,float* out,
                               double* scratch,std::size_t queries,std::size_t prefix,
                               std::size_t sinks,std::size_t window,
                               std::size_t width,std::size_t q_stride,std::size_t kv_stride);

// Normalized block Sylvester-Hadamard for Prism folded weights. Forward
// applies H*D, inverse applies D*H. Optional signs is width values of +/-1;
// nullptr means identity. In-place; invalid parameters leave values unchanged.
bool prism_hadamard(float* values,std::size_t width,std::size_t block,
                     const std::int32_t* signs,bool inverse);

// Single sequence/layer/head. Storage is contiguous token-major FP32 and grows
// on demand up to capacity; pointers may change after any append.
class KVCache {
public:
    KVCache(std::size_t width, std::size_t capacity);
    bool append(const float* key, const float* value);
    bool rewind(std::size_t length);
    void reset();
    std::size_t size() const { return length_; }
    std::size_t width() const { return width_; }
    std::size_t capacity() const { return capacity_; }
    const float* keys() const { return keys_.data(); }
    const float* values() const { return values_.data(); }
private:
    std::size_t width_, capacity_, length_ = 0;
    std::vector<float> keys_, values_;
};
}

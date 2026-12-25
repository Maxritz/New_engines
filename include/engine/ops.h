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
class KVCache;
bool attention(const float* query, const float* keys, const float* values,
               float* out, std::size_t length, std::size_t width);

// Strided token-major cache, with `width` floats at the start of each row.
// `scores` is caller-owned scratch of at least length + width doubles. Buffers must not overlap.
bool attention_strided(const float* query, const float* keys, const float* values,
                       float* out, double* scores, std::size_t length,
                       std::size_t width, std::size_t stride);

// GQA head-blocked attention for one query token across all (q_heads, kv_heads):
// loops (kv_head, key_pos) outer and the GQA group g = 0..(q_heads/kv_heads - 1)
// inner so each cached K/V row is read once instead of q_heads/kv_heads times.
// Exact FP64 accumulation matching attention_strided.
// `scores` is caller-owned scratch of at least group * (length + head_dim) doubles,
// where group = q_heads / kv_heads. If nullptr, internal scratch is used.
bool attention_gqa_head_blocked(const float* query, const float* keys, const float* values,
                                float* out, double* scores, std::size_t length,
                                std::size_t q_heads, std::size_t kv_heads,
                                std::size_t head_dim, std::size_t q_stride,
                                std::size_t kv_stride);

// TurboQ4 packed-read attention: dequantize the head slice from the packed
// cache instead of reading a retained FP32 view. Dequantizes per chunk
// (kernel allocates via scratch_k/scratch_v, chunked internally).scores layout
// matches the FP32 kernels (length doubles, then head_dim doubles of sums).
// Consumes no memory beyond packed storage + scratch buffers + scores.
bool attention_strided_packed(const float* query, const KVCache& cache, std::size_t kv_head,
                              float* out, double* scores, std::size_t length,
                              std::size_t chunk, float* scratch_k, float* scratch_v);
// Windowed variant: attended set is sinks [0, sinks) + window [max(sinks, total-window), total).
// scratch_k/scratch_v must each hold (sinks + window) * head_dim floats.
bool attention_windowed_packed(const float* query, const KVCache& cache, std::size_t kv_head,
                               float* out, double* scores, std::size_t total,
                               std::size_t sinks, std::size_t window,
                               float* scratch_k, float* scratch_v,
                               bool v_prune, double v_margin);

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

// Single sequence/layer/head. Storage is token-major and grows on demand up
// to capacity; pointers may change after any append.
// KVPrecision::FP32 (default) keeps the raw FP32 cache (exact).
// KVPrecision::TurboQ4 stores each kv-head slice as a FP32 L2 norm plus
// nibble-packed 4-bit indices over a deterministic seeded 2D block rotation
// (planar-inspired 4-bit, not the upstream kernel). Attention kernels that
// support packed reads dequantize the slice per chunk — the engine never
// retains a full FP32 view in TurboQ4 mode. keys()/values() are FP32 mode
// only; TurboQ4 callers must use dequantize_head_range()/dequantize_full().
// This is an approximation and is never lossless parity.
enum class KVPrecision { FP32 = 0, TurboQ4 = 1 };
class KVCache {
public:
    KVCache(std::size_t width, std::size_t capacity, KVPrecision precision = KVPrecision::FP32,
            std::size_t head_dim = 0);
    bool append(const float* key, const float* value);
    bool rewind(std::size_t length);
    void reset();
    void set_precision(KVPrecision precision);  // requires size()==0
    KVPrecision precision() const { return precision_; }
    // TurboQ4: per-kv-head-slice geometry (0 in FP32 mode).
    std::size_t head_dim() const { return head_dim_; }
    std::size_t kv_heads() const { return kv_heads_; }
    std::size_t size() const { return length_; }
    std::size_t width() const { return width_; }
    std::size_t capacity() const { return capacity_; }
    const float* keys() const;  // FP32 mode only; TurboQ4 returns nullptr
    const float* values() const;  // FP32 mode only; TurboQ4 returns nullptr
    // TurboQ4: dequantize kv-head slice [start, start+length) into scratch
    // (scratch must hold length * head_dim floats). False if unsupported.
    bool dequantize_head_range(std::size_t kv_head, std::size_t start, std::size_t length, float* scratch) const;
    // Same for the VALUE slice.
    bool dequantize_value_head_range(std::size_t kv_head, std::size_t start, std::size_t length, float* scratch) const;
    // Materialize the full live view (diagnostics) into the given vectors.
    bool dequantize_full(std::vector<float>& keys, std::vector<float>& values) const;
    // Actual logical storage bytes (packed norm + pack bytes in TurboQ4 mode).
    std::uint64_t storage_bytes() const;
private:
    std::size_t width_, capacity_, length_ = 0;
    KVPrecision precision_ = KVPrecision::FP32;
    std::size_t head_dim_ = 0, kv_heads_ = 0, pack_head_ = 0;
    // FP32 mode backing storage.
    std::vector<float> keys_, values_;
    // TurboQ4 packed storage (per kv head, per position):
    // norms indexed [position * kv_heads_ + kv_head]; packs indexed
    // [(position * kv_heads_ + kv_head) * pack_head_ + byte].
    std::vector<float> k_norms_, v_norms_;
    std::vector<std::uint8_t> k_pack_, v_pack_;
};
}

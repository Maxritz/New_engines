#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "engine/ops.h"
#include "engine/trace.h"
#include "engine/expert_file_cache.h"

namespace engine::cpu {
// TiledOnline is a CPU FlashAttention-style experiment, not GPU FlashAttention-2.
enum class PrefillAttention { Strided, TiledOnline, WindowedSink };
// Defaults for windowed sink attention; callers may override via
// set_windowed_sink_attention. Only whole-program defaults — the engine never
// silently switches to windowed attention.
inline constexpr std::size_t kDefaultWindowedSinks = 4;
inline constexpr std::size_t kDefaultWindowedWindow = 256;
enum class ActivationPolicy { FP32, ExperimentalQ8, ExperimentalGgmlQ8 };
// Restricted dense Llama, Llama softmax top-k MoE, and Qwen3 MoE token-ID
// inference. Full-head unscaled RoPE, no biases; unsupported architecture,
// routing, tensor and Qwen3 MoE metadata variants are rejected. Qwen's GPT-2
// tokenizer/chat template is not provided by SpmTokenizer. An optional
// llama.cpp-backed adapter and restricted example are separate from this API;
// callers otherwise supply token IDs and handle sampling, EOS and conversion.
// Model/file remain immutable during construction. Not thread-safe.
// Diagnostic last-token tensor observer. Called synchronously; data is borrowed
// until return. layer == size_t(-1) denotes final norm/logits. Disabled by default.
using TensorObserver = void (*)(void* user, const char* name, std::size_t layer,
                                const float* data, std::size_t count);
// Synchronous diagnostic after exact router selection, before expert execution.
// IDs are token-major [tokens, experts_used], borrowed only until return. Order
// is the execution accumulation order, not necessarily router rank. Callback
// exceptions cause normal forward rollback; side effects are not rolled back.
using MoeRouteObserver = void (*)(void* user, std::size_t layer, const std::size_t* ids,
                                  std::size_t tokens, std::size_t experts_used);
// Same selection; provides per-slot weights in the same token-major order.
using MoeRouteWeightObserver = void (*)(void* user, std::size_t layer, const float* weights,
                                      std::size_t tokens, std::size_t experts_used);
// One token for an existing independent sequence; results follow input order.
struct SequenceToken { std::uint64_t sequence_id; std::int32_t token; };
// Limits and counters cover retained per-worker general MoE vector capacity,
// not allocator overhead, routing vectors, KV, or transient allocations.
struct MoeScratchStats { std::size_t limit_bytes=0, retained_bytes=0, peak_bytes=0; std::uint64_t reused_calls=0, evictions=0; };
// Experimental CPU-only file-backed experts. The file must remain immutable
// for the model lifetime. Cache budget covers retained logical payload only.
// Next-layer prediction runs router scoring on the submitter and schedules at
// most one background CPU file-prefetch job; it may be skipped when busy.
struct CpuExpertOffload {
    std::size_t cache_bytes=0;
    bool prefetch_next_layer=false;
    // 0 disables splitting; otherwise a quantization-aligned intermediate width.
    // Top slices have priority in the bounded logical cache; bottom gate/up
    // hints may run on a background thread. Partial down projections are added,
    // so FP rounding may differ; temporary buffers are outside the cache budget.
    std::size_t split_hidden=0;
    // During supported speculative generation, route observations from a
    // topology-compatible draft synchronously hint the target cache. Unverified
    // hints never replace target routing. This can slow down draft generation.
    bool draft_lookahead=false;
};
struct SequenceTokens { std::uint64_t sequence_id; std::vector<std::int32_t> tokens; };
class LlamaModel {
public:
    // context <= model training context. max_weight_bytes limits GGUF tensor
    // allocations; KV storage and scratch memory are additional.
    LlamaModel(const std::string& path, std::size_t context, std::uint64_t max_weight_bytes);
    // Only non-expert resident tensors count toward max_weight_bytes in this
    // overload; cached and transient expert buffers and KV are additional.
    LlamaModel(const std::string& path, std::size_t context, std::uint64_t max_weight_bytes,
               CpuExpertOffload offload);
    // Opt-in 4-bit planar-inspired KV quantization (approximation, not
    // lossless parity). TurboQ4 (PlanarQuant-inspired) stores K/V positions as
    // FP32 norms + nibble-packed indices over a deterministic seeded 2D block
    // rotation. Requires every default/sequence cache to be empty (size==0);
    // throws otherwise. New sequences inherit the precision set here.
    // Default is FP32 (exact); this remains opt-in. Drift is quantized-KV
    // approximation, never parity.
    void set_kv_precision(KVPrecision precision);
    KVPrecision kv_precision() const;
    // Exact prompt-prefix cache (opt-in, off by default): after a successful
    // fresh-sequence prefill the per-layer KV state is snapshotted (bounded by
    // the configured context). A later prefill on a fresh default sequence that
    // shares a cached prefix restores the exact cache state and recomputes
    // only the remaining tokens. Only exact-prefix matches, never fuzzy
    // matches. The restored path recomputes only the suffix and reproduces the
    // uncached engine's logits (bit-for-bit under the default FP32 batch
    // dispatch, verified by the engine tests; dispatch-heavy paths with
    // quantized/AVX2 weights are not guaranteed bit-identical). The all-logits
    // path never restores (restored positions' logits are not retained). Keeps
    // up to 4 entries (LRU); a snapshot over 1 GiB is kept alone. A precision
    // switch clears the cache.
    void set_prefix_cache(bool enabled = true);
    void clear_prefix_cache();
    std::size_t prefix_cache_entry_count() const;
    bool prefix_cache_enabled() const;
    // Number of fresh-sequence prefills that restored a cached prefix.
    std::size_t prefix_cache_restore_hits() const;
    // Opt-in approximation (off by default, never parity): route each token to
    // at most `cap` of the `expert_used` routed experts. The surviving weights
    // are renormalized to sum to one and discarded experts are skipped. This
    // changes the output — a bandwidth/quality trade-off, not parity. 0
    // (default) disables the cap.
    void set_moe_top_k_cap(std::size_t cap);
    std::size_t moe_top_k_cap() const;
    // Opt-in 2-level output-head screen (off by default, output-changing):
    // every vocabulary row is scored on a lazily-built COPY of the head where
    // every weight is rounded to IEEE-754 binary16 (2 bytes/weight), using fp32
    // arithmetic over the rounded weights — an fp16-weight screening pass, not
    // the native packed head path and not a bit-exact approximation. The top
    // `min(head_screen_candidates() ? head_screen_candidates() : 128, vocab)`
    // rows by screened score are then re-ranked exactly from the full fp32
    // head. Non-candidate rows keep the screened scores, so logits are NOT
    // bit-identical to the plain head — argmax/ranking may change. A count of 0
    // uses the default (128); a count >= vocab re-ranks every row, reproducing
    // the plain head. Not a bandwidth or quantization claim and never parity:
    // the screen is built lazily on the first projection after the flag is
    // enabled (~2 bytes/weight over vocab x width), once per model lifetime.
    void set_head_screen(bool enabled);
    bool head_screen_enabled() const;
    void set_head_screen_candidates(std::size_t max_candidates);
    std::size_t head_screen_candidates() const;
    // Sum of packed logical storage bytes across default-sequence layer caches
    // (packed norm+pack bytes in TurboQ4 mode, exact FP32 bytes otherwise).
    std::uint64_t kv_storage_bytes() const;
    // Snapshot does not wait for background hints.
    ExpertFileCacheStats expert_cache_stats() const;
    // Wait for the single optional cross-layer hint job, if any.
    void wait_expert_prefetch();
    // Optional synchronous lookahead hint for this model's layer/expert IDs,
    // e.g. collected from an aligned draft. IDs are validated before I/O;
    // true router demand always determines execution. No-op if budget is too
    // small for a slice; errors propagate. Requires CpuExpertOffload.
    void prefetch_moe_experts(std::size_t layer,const std::vector<std::size_t>& expert_ids);
    ~LlamaModel();
    LlamaModel(LlamaModel&&) noexcept;
    LlamaModel& operator=(LlamaModel&&) noexcept;
    LlamaModel(const LlamaModel&) = delete;
    LlamaModel& operator=(const LlamaModel&) = delete;
    // Process one token and return next-token logits. On error cache is rewound.
    std::vector<float> decode(std::int32_t token);
    // Layer-major causal prefill, batching supported matrix formats.
    std::vector<float> prefill(const std::vector<std::int32_t>& tokens);
    // Chunked-prefill building block: false skips vocabulary projection and
    // returns an empty vector while still committing the chunk's KV state.
    std::vector<float> prefill(const std::vector<std::int32_t>& tokens,bool want_logits);
    // Process a causal chunk on the default sequence and return all logits in
    // token-major order (tokens.size() * vocab_size()). The result_norm and
    // result_output observer stages are also token-major for this call. Uses
    // batched kernels; rounding may differ from sequential decode. On failure
    // KV is rewound. Logits storage is additional to the weight memory limit.
    std::vector<float> prefill_all_logits(const std::vector<std::int32_t>& tokens);
    // Rewind only the default sequence, retaining the prefix KV.
    void rewind(std::size_t position);
    // Continuous batch lifecycle. The caller owns scheduling and may add/remove
    // sequences between calls. Each sequence has a full context-sized KV
    // cache limit, separate from the default prefill/decode sequence and other IDs.
    // KV backing memory grows on demand up to the configured context limit.
    // All IDs in a batch must be distinct; one token per sequence per call.
    // On any failure all positions and committed KV lengths remain unchanged.
    // Returns logits per input in the same order. Empty batches are rejected.
    // Model and these operations are not concurrent/reentrant.
    void create_sequence(std::uint64_t sequence_id);
    void remove_sequence(std::uint64_t sequence_id);
    void reset_sequence(std::uint64_t sequence_id);
    // Discard committed suffix KV. position must not exceed the current length;
    // invalid IDs/positions throw without changing any sequence. Retained prefix
    // must belong to this sequence's current history: positions are not durable
    // checkpoint handles across reset, removal, or rewriting of that history.
    // Coordinate with any scheduler: queued tokens are not modified.
    void rewind_sequence(std::uint64_t sequence_id, std::size_t position);
    // Causal multi-token prefill on one continuous sequence, with full logits
    // in token-major order. It reuses the default prefill kernels but keeps
    // the default sequence unchanged. Not reentrant, including observers.
    // On error, the target sequence's committed position is unchanged.
    std::vector<float> prefill_sequence_all_logits(std::uint64_t sequence_id,
                                                    const std::vector<std::int32_t>& tokens);
    // One layer-major forward for a ragged batch of independent causal chunks.
    // Nonempty chunks and distinct IDs required. Output is grouped in input
    // order, then token order. All KV positions rewind on any failure; observer
    // side effects cannot be rolled back. Batched arithmetic may round differently.
    std::vector<std::vector<float>> prefill_sequences_all_logits(const std::vector<SequenceTokens>& batch);
    std::size_t sequence_position(std::uint64_t sequence_id) const;
    void copy_sequence_kv(std::uint64_t sequence_id,std::size_t layer,
                          std::vector<float>& keys,std::vector<float>& values) const;
    std::vector<std::vector<float>> decode_sequences(const std::vector<SequenceToken>& batch);
    // For decode_sequences, observer stages are always batch-major; unlike
    // prefill, result_norm/result_output include every participating sequence.
    // Optional non-owning, per-instance trace sink; nullptr disables timing.
    // Like the model itself, tracing is not thread-safe.
    void set_trace(Trace* trace);
    void set_tensor_observer(TensorObserver observer, void* user = nullptr);
    void set_moe_route_observer(MoeRouteObserver observer, void* user = nullptr);
    MoeRouteObserver moe_route_observer() const;
    void* moe_route_observer_user() const;
    void set_moe_route_weight_observer(MoeRouteWeightObserver observer, void* user = nullptr);
    MoeRouteWeightObserver moe_route_weight_observer() const;
    void* moe_route_weight_observer_user() const;
    std::size_t moe_expert_count() const;
    std::size_t moe_layer_count() const;
    bool draft_expert_lookahead_enabled() const;
    // Diagnostic only: when enabled, prefill layer stages contain all tokens
    // in token-major order instead of the final token. Final norm/logits stay last-token.
    void set_observe_all_prefill_tokens(bool enabled);
    // Experimental, default off: partition default-sequence decode history
    // across CPU threads. Prefill/continuous-batch attention is unchanged.
    void set_split_history_attention(bool enabled);

    // Copy committed, token-major KV state for a layer; diagnostics, not thread-safe.
    void copy_kv_cache(std::size_t layer, std::vector<float>& keys, std::vector<float>& values) const;
    // Persistent CPU workers including calling thread, 1..64. Model is not thread-safe.
    // Opt-in retained worker scratch for general MoE; 0 disables and releases.
    // The limit bounds bytes retained between calls, not transient peak memory.
    // Changing the limit clears scratch and resets counters. Model is non-reentrant.
    void set_moe_scratch_limit(std::size_t bytes);
    MoeScratchStats moe_scratch_stats() const;
    void set_threads(std::size_t threads);
    std::size_t threads() const;
    // Explicitly enable/disable tiled gate/up scheduling and SiLU during prefill.
    // By default it is selected automatically for dense Llama FP32 activations, >=16
    // prefill tokens and exactly two threads; calling this overrides the default.
    void set_fused_ffn(bool enabled);
    // Experimental two-thread scheduling for exactly eight prefill tokens.
    void set_short_prefill_parallel(bool enabled);
    // Combine Q/K/V batch scheduling into a single worker-pool dispatch.
    void set_fused_qkv(bool enabled);
    // Opt-in shared pool dispatch across gate/up rows during decode.
    void set_decode_ffn_parallel(bool enabled);
    // Experimental: cache a second Q8_0 head layout for FP32 activations.
    // Returns false if the head format/CPU is unsupported; memory is extra.
    // Identical live instances may share this process-local prepared layout.
    bool set_packed_q8_head(bool enabled);
    // Logical layout bytes for this instance; shared layouts are not additive.
    std::size_t packed_q8_head_bytes() const;
    // Opt-in Q4_K/Q8_K block scale reuse for FFN down.
    void set_q4k_scale_cache(bool enabled);
    // Optional expanded Q5_0 V/output weights for Q8 activations; memory extra.
    bool set_integer_q5_attention(bool enabled);
    std::size_t integer_q5_attention_bytes() const;
    // Optional expanded IQ4_NL Q/K/V weights for Q8 activations; memory extra.
    bool set_integer_iq4_qkv(bool enabled);
    std::size_t integer_iq4_qkv_bytes() const;
    // Optional expanded IQ4_NL gate/up weights for Q8 activations; memory extra.
    bool set_integer_iq4_ffn(bool enabled);
    std::size_t integer_iq4_ffn_bytes() const;
    // Opt-in additional packed Q8_0 head layout for integer activation dots.
    bool set_integer_q8_head(bool enabled);
    std::size_t integer_q8_head_bytes() const;
    // Opt-in four-chain packed head dot product; rounding may differ.
    void set_packed_head_four(bool enabled);
    // Experimental approximate Q8 activations for supported quantized weights;
    // unsupported matrix types retain FP32 activations. Reset before switching.
    void set_q8_activations(bool enabled);
    ActivationPolicy activation_policy() const;
    // ggml Q8_0/Q8_1/Q8_K quantization for supported types; others use FP32.
    // In MoE the router and expert FFN remain FP32 activation.
    void set_ggml_q8_activations(bool enabled);
    // Disable quantized activations for head only, retaining packed FP32 head.
    void set_ggml_q8_head(bool enabled);
    // Select prefill attention; decode continues to use the strided path.
    // WindowedSink is an opt-in sibling of TiledOnline: prefill uses the tiled
    // windowed-causal op (sinks tiles + local window tiles, ~3/4 of k-blocks
    // skipped) and decode uses the windowed single-query path (same attended
    // set). When windowed sink attention is active, use set_windowed_sink_attention
    // to change the window/sink counts; set_prefill_attention is not needed for
    // configuration, it only enables the mode with the current config.
    void set_prefill_attention(PrefillAttention mode);
    // Configure and enable windowed sink attention (sinks pinned at absolute
    // stream positions [0, sinks), rolling window of `window` positions). RoPE is
    // always applied at absolute stream position, never ring-slot index. Decode
    // and prefill (including prefill_all_logits and sequence paths) use it
    // consistently. Requires window >= 1, sinks >= 1, window <= context, and
    // sinks < window (invalid values throw). window == 0 disables the mode
    // (exact default path restored).
    void set_windowed_sink_attention(std::size_t window = kDefaultWindowedWindow, std::size_t sinks = kDefaultWindowedSinks);
    // Optional score-threshold V-pruning. Applies to decode (and the sequence
    // paths) only — prefill always computes the attended set exactly, never
    // pruned. margin <= 0 disables. When enabled, rolling-window tokens whose
    // score is more than margin below the running max are dropped before
    // softmax; sinks (absolute positions < sinks) are pinned and are never
    // pruned. V is accumulated only for the kept tokens, so the softmax
    // denominator is recomputed over the kept set — this is an approximation,
    // not lossless parity. Call site must label it as such. Changing the
    // margin while any positions are committed requires reset.
    void set_v_prune_margin(float margin);
    void reset();
    std::size_t position() const;
    std::size_t context_size() const;
    std::size_t vocab_size() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}

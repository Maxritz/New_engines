#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "engine/trace.h"

namespace engine::cpu {
// TiledOnline is a CPU FlashAttention-style experiment, not GPU FlashAttention-2.
enum class PrefillAttention { Strided, TiledOnline };
enum class ActivationPolicy { FP32, ExperimentalQ8, ExperimentalGgmlQ8 };
// Restricted dense Llama or Llama softmax top-k MoE, unscaled full-head RoPE,
// no biases; unsupported architectures/routing variants are rejected.
// Model/file remain immutable during construction. Not thread-safe.
// Diagnostic last-token tensor observer. Called synchronously; data is borrowed
// until return. layer == size_t(-1) denotes final norm/logits. Disabled by default.
using TensorObserver = void (*)(void* user, const char* name, std::size_t layer,
                                const float* data, std::size_t count);
// One token for an existing independent sequence; results follow input order.
struct SequenceToken { std::uint64_t sequence_id; std::int32_t token; };
class LlamaModel {
public:
    // context <= model training context. max_weight_bytes limits GGUF tensor
    // allocations; KV storage and scratch memory are additional.
    LlamaModel(const std::string& path, std::size_t context, std::uint64_t max_weight_bytes);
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
    // Continuous batch lifecycle. The caller owns scheduling and may add/remove
    // sequences between calls. Each sequence reserves a full context-sized KV
    // cache, separate from the default prefill/decode sequence and other IDs.
    // All IDs in a batch must be distinct; one token per sequence per call.
    // On any failure all positions and committed KV lengths remain unchanged.
    // Returns logits per input in the same order. Empty batches are rejected.
    // Model and these operations are not concurrent/reentrant.
    void create_sequence(std::uint64_t sequence_id);
    void remove_sequence(std::uint64_t sequence_id);
    void reset_sequence(std::uint64_t sequence_id);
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
    // Diagnostic only: when enabled, prefill layer stages contain all tokens
    // in token-major order instead of the final token. Final norm/logits stay last-token.
    void set_observe_all_prefill_tokens(bool enabled);
    // Copy committed, token-major KV state for a layer; diagnostics, not thread-safe.
    void copy_kv_cache(std::size_t layer, std::vector<float>& keys, std::vector<float>& values) const;
    // Persistent CPU workers including calling thread, 1..64. Model is not thread-safe.
    void set_threads(std::size_t threads);
    std::size_t threads() const;
    // Experimental bounded active wait; zero (default) uses sleeping workers.
    void set_pool_spin_iterations(std::size_t iterations);
    // Opt-in eight-token tiled gate/up scheduling and SiLU during prefill.
    void set_fused_ffn(bool enabled);
    // Opt-in F16C scale conversion in FP32-activation GEMM8.
    void set_prefill_f16c(bool enabled);
    // Opt-in F16C scale conversion in eligible FP32 decode GEMV.
    void set_decode_f16c(bool enabled);
    // Experimental IQ4 two-row decode gate/up GEMV.
    void set_decode_iq4_rows2(bool enabled);
    // Experimental two-thread scheduling for exactly eight prefill tokens.
    void set_short_prefill_parallel(bool enabled);
    // Combine Q/K/V batch scheduling into a single worker-pool dispatch.
    void set_fused_qkv(bool enabled);
    // Opt-in shared pool dispatch across gate/up rows during decode.
    void set_decode_ffn_parallel(bool enabled);
    // Opt-in SiLU within each parallel gate/up row tile (requires parallel mode).
    void set_decode_ffn_tile_activation(bool enabled);
    // Experimental: cache a second Q8_0 head layout for FP32 activations.
    // Returns false if the head format/CPU is unsupported; memory is extra.
    bool set_packed_q8_head(bool enabled);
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
    // Optional conversion policy for controlled packed-head experiments.
    void set_packed_head_f16c(bool enabled);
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
    void set_prefill_attention(PrefillAttention mode);
    void reset();
    std::size_t position() const;
    std::size_t vocab_size() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}

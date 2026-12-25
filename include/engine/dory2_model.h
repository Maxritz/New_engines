#pragma once
#include "engine/llama_model.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::cpu {

// Parsed and validated metadata/schema summary for an NVIDIA Nemotron-Labs Dory2.0
// (general.architecture = "dory2") GGUF checkpoint.
struct Dory2Spec {
    std::size_t block_count = 0;
    std::size_t input_layer_count = 0;
    std::size_t recurrent_layer_count = 0;
    std::size_t output_layer_count = 0;
    std::size_t embedding_length = 0;
    std::size_t feed_forward_length = 0;
    std::size_t head_count = 0;
    std::size_t head_count_kv = 0;
    std::size_t key_length = 0;
    std::size_t value_length = 0;
    std::size_t context_length = 0;
    std::size_t vocab_size = 0;
    float rms_eps = 1e-5f;
    std::string layer_pattern;
    std::string recurrent_kv_cache_mode;
    std::size_t num_loops = 1;
    std::size_t loop_adapter_rank = 0;
    std::size_t loop_cond_hidden = 0;
    std::size_t loop_cond_max_loops = 0;
    std::size_t loop_cond_input = 0;
    bool loop_input_mixing = false;
    std::size_t ssm_conv_kernel = 0;
    std::size_t ssm_group_count = 0;
    std::size_t ssm_householder_count = 0;
    std::size_t ssm_inner_size = 0;
    std::size_t ssm_state_size = 0;
    std::size_t ssm_time_step_rank = 0;
    std::size_t ssm_blocks = 0;
    std::size_t attn_blocks = 0;
    std::size_t ffn_blocks = 0;
    std::size_t loop_blocks = 0;
};

// Validates a dory2 GGUF header (including split part 1 of a multi-part GGUF)
// without loading tensor weights. Throws std::runtime_error on schema mismatch.
Dory2Spec inspect_dory2_gguf(const std::string& path);

// Native CPU Dory2.0 looped hybrid SSM/GQA/FFN decoder (one sequence).
// Architecture schema matches NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF:
//   - Input stage (blk.0 .. blk.input_layer_count-1) executed once per token
//   - Loop stage (blk.input_layer_count .. blk.block_count-1) executed num_loops
//     times with per-loop FiLM conditioning, rank-r gated adapters, and per_loop
//     KV/SSM recurrent states
//   - Interleaved blocks: 'M' (Householder-DeltaNet SSM), '-' (2-matrix ReLU^2 FFN),
//     '*' (GQA attention with head-blocked prefill/decode kernel)
// NOTE: Tested end-to-end against a real-format synthetic fixture matching all
// dory2 metadata and tensor shapes, and header-validated against
// Nemotron-Labs-Dory2.0-4B-2.7G-DMix-Q4_K_M.gguf.001 (the full 43-part ~2.7 GB
// checkpoint exceeds single-sandbox download/memory limits). Cross-check final
// activation/loop-embedding formulas against a full checkpoint when available.
class Dory2Model {
public:
    class Snapshot {
        friend class Dory2Model;
        std::shared_ptr<const int> owner_;
        std::size_t pos_ = 0;
        std::vector<float> latent_state_;
        std::vector<std::vector<float>> keys_, values_;
        std::vector<std::vector<float>> ssm_conv_, ssm_state_;
    };

    Dory2Model(const std::string& path, std::size_t context, std::uint64_t max_weight_bytes,
               bool q8_activations = true);
    ~Dory2Model();
    Dory2Model(Dory2Model&&) noexcept;
    Dory2Model& operator=(Dory2Model&&) noexcept;
    Dory2Model(const Dory2Model&) = delete;
    Dory2Model& operator=(const Dory2Model&) = delete;

    const Dory2Spec& spec() const noexcept;
    std::size_t position() const noexcept;
    std::size_t vocab_size() const noexcept;
    std::vector<float> decode(std::int32_t token);
    std::vector<float> prefill(const std::vector<std::int32_t>& tokens);
    Snapshot snapshot() const;
    void restore(const Snapshot&);
    void reset() noexcept;
    void set_tensor_observer(TensorObserver, void* user = nullptr) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::cpu

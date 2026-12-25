#pragma once
#include "engine/hybrid.h"
#include "engine/llama_model.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::cpu {
// Metadata for already-present MTP (nextn_predict_layers) blocks in a Qwen3.5 GGUF.
// Exposes resident MTP head inventory without executing it yet.
struct MtpHeadInfo {
    std::size_t layer_count = 0;
    std::size_t first_layer_index = 0;
    std::uint64_t total_tensor_bytes = 0;
    std::vector<std::string> tensor_names;
    bool present() const noexcept { return layer_count > 0; }
};
// Native CPU dense Qwen3.5 text decoder. Restricted to separate QKV/SSM
// tensors, ordinary text positions and unscaled RoPE. Supports explicit/identity Prism
// input and tied-embedding transforms; no MoE, grouped-Prism GDN or MTP execution, multimodal input or continuous batching. Extra MTP
// layers in the file are discovered via mtp_head_info() but not executed. Single-submitter; token IDs are supplied
// by the caller. Weights count against max_weight_bytes, KV/snapshots do not.
class Qwen35Model {
public:
    class Snapshot {
        friend class Qwen35Model;
        std::shared_ptr<const int> owner_;
        std::size_t position_=0;
        std::vector<std::vector<float>> keys_,values_;
        std::vector<HybridState::Snapshot> recurrent_;
    };
    // q8_activations: pack activations with the Q8_0/ggml-Q8 path for matrices whose cols are 32-aligned (default on).
    // Pass false for the lossless FP32-activation path (reference-matching).
    Qwen35Model(const std::string& path,std::size_t context,std::uint64_t max_weight_bytes,bool q8_activations=true);
    ~Qwen35Model();
    Qwen35Model(Qwen35Model&&) noexcept;
    Qwen35Model& operator=(Qwen35Model&&) noexcept;
    Qwen35Model(const Qwen35Model&)=delete;
    Qwen35Model& operator=(const Qwen35Model&)=delete;
    std::size_t position() const noexcept;
    std::size_t vocab_size() const noexcept;
    const MtpHeadInfo& mtp_head_info() const noexcept;
    // Both methods roll back all KV and recurrent state if an exception occurs.
    std::vector<float> decode(std::int32_t token);
    std::vector<float> prefill(const std::vector<std::int32_t>& tokens);
    Snapshot snapshot() const;
    // Snapshot is valid only for the originating live model. Restore is atomic.
    void restore(const Snapshot& snapshot);
    void reset() noexcept;
    void set_threads(std::size_t threads);
    std::size_t threads() const noexcept;
    void set_tensor_observer(TensorObserver observer,void* user=nullptr) noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}

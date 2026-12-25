#pragma once
#include "engine/hybrid.h"
#include "engine/tensor.h"
#include <cstddef>
#include <vector>
#include <utility>

namespace engine::cpu {
class ThreadPool;
// One Qwen3.5 linear-attention layer's native CPU mixer. The caller supplies
// the RMS-normalized layer input and applies residual/FFN separately. Matrix
// weights must already be in their expected input basis (Prism transforms are
// NOT applied by this class). Not thread-safe. No GPU or model loading here.
class Qwen35LinearMixer {
public:
    struct Weights {
        Matrix qkv, z, beta, alpha, output;
        std::vector<float> conv, dt_bias, a, norm;
    };
    Qwen35LinearMixer(std::size_t width,std::size_t dimension,std::size_t key_heads,
                      std::size_t value_heads,std::size_t kernel,float epsilon,Weights weights);
    // Process one token. Output has width floats and must not alias input.
    // State is restored if computation throws. The caller must separately roll
    // back the rest of the transformer state on a later-layer failure.
    void step(const float* normalized_input,float* output);
    // Process count tokens in a batch, reusing weight reads across projections.
    void step_batch(const float* normalized_input,float* output,std::size_t count);
    void set_thread_pool(ThreadPool* pool) noexcept { pool_=pool; }
    HybridState::Snapshot snapshot() const { return state_.snapshot(); }
    void restore(const HybridState::Snapshot& snapshot) { state_.restore(snapshot); }
    void restore(HybridState::Snapshot&& snapshot) { state_.restore(std::move(snapshot)); }
    void reset() noexcept { state_.reset(); }
    using Observer = void (*)(void*,const char*,std::size_t,const float*,std::size_t);
    void set_observer(Observer observer,void* user,std::size_t layer) noexcept { observer_=observer;user_=user;layer_=layer; }
    // Mark which learned projections have Prism-folded input bases.
    void set_prism(std::size_t block,std::vector<std::int32_t> input_signs,
                   std::vector<std::int32_t> output_signs,bool qkv,bool z,
                   bool beta,bool alpha,bool output);
    void set_ggml_q8_activations(bool enabled) noexcept { ggml_q8_=enabled; }
    std::size_t position() const noexcept { return state_.position(); }
private:
    std::size_t width_,dim_,kh_,vh_,channels_,kernel_;
    float epsilon_;
    bool ggml_q8_=false;
    std::size_t prism_block_=0;std::vector<std::int32_t> prism_input_,prism_output_;
    bool prism_qkv_=false,prism_z_=false,prism_beta_=false,prism_alpha_=false,prism_out_=false;
    Observer observer_=nullptr;void* user_=nullptr;std::size_t layer_=0;
    ThreadPool* pool_=nullptr;
    Weights weights_;
    HybridState state_;
};
}

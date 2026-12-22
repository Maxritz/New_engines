#pragma once
#include <cstddef>
#include <vector>

namespace engine::cpu {
// Sequence-local FP32 recurrent state for a single gated DeltaNet layer.
// The buffers are intentionally exposed only through validated snapshots.
class HybridState {
public:
    struct Snapshot {
        std::size_t dimension=0, key_heads=0, value_heads=0, channels=0, kernel=0, position=0;
        std::vector<float> recurrent, convolution;
    };
    HybridState(std::size_t dimension,std::size_t key_heads,std::size_t value_heads,
                std::size_t channels,std::size_t kernel);
    void reset() noexcept;
    Snapshot snapshot() const;
    // Reject mismatched dimensions or corrupted sizes without changing state.
    void restore(const Snapshot& snapshot);
    // Move restore performs no allocation after validation.
    void restore(Snapshot&& snapshot);
    std::size_t position() const noexcept { return position_; }
    // Step computes depthwise causal convolution on qkv input and updates its
    // history. Kernel is [channels,kernel], oldest sample first. Output and
    // input must be non-overlapping. No SiLU is applied.
    void convolution_step(const float* input,const float* kernel,float* output);
    // Scalar-gate GDN step on normalized q and k. Q/K are [key_heads,dimension],
    // V/output [value_heads,dimension], log_decay/beta [value_heads]. State is
    // [value_heads,dimension(value),dimension(key)]; grouped heads use ggml's
    // tiled head mapping. No caller buffer may alias state or another output.
    // Position advances once per GDN step; convolution and GDN are separate so
    // graph callers can perform SiLU and Q/K normalization between them.
    void delta_step(const float* q,const float* k,const float* v,const float* log_decay,
                    const float* beta,float* output);
private:
    std::size_t dim_,kh_,vh_,channels_,kernel_,position_=0;
    // Reused per-layer workspace; never part of the observable sequence state.
    std::vector<float> state_,conv_,delta_;
};
}

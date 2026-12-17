#pragma once
#include "engine/ops.h"
#include <cstddef>
#include <vector>

namespace engine::cpu {
// One-head, unscaled interleaved-RoPE transformer layer for reference/testing.
// Matrices are FP32 row-major; Q/K/V/O are [width,width], gate/up are
// [hidden,width], and down is [width,hidden]. This is not a GGUF model adapter.
struct LayerWeights {
    std::size_t width, hidden;
    float epsilon, rope_base;
    std::vector<float> attention_norm, ffn_norm, q, k, v, o, gate, up, down;
};
class DecoderLayer {
public:
    DecoderLayer(LayerWeights weights, std::size_t context);
    // Advance exactly one position; input and output must be width elements and
    // must not overlap. Returns false without modifying cache if input is invalid
    // or the context is full. Weights and inputs must contain finite values.
    bool forward(const float* input, float* output);
    bool rewind(std::size_t length) { return cache_.rewind(length); }
    void reset() { cache_.reset(); }
    std::size_t position() const { return cache_.size(); }
private:
    LayerWeights weights_;
    KVCache cache_;
};
}

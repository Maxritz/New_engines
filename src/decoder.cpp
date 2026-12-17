#include "engine/decoder.h"
#include "engine/cpu.h"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine::cpu {
namespace {
bool matrix_size(std::size_t a, std::size_t b, const std::vector<float>& v) {
    return b && a <= std::numeric_limits<std::size_t>::max() / b && v.size() == a*b;
}
}
DecoderLayer::DecoderLayer(LayerWeights weights, std::size_t context)
    : weights_(std::move(weights)), cache_(weights_.width, context) {
    const auto n=weights_.width, h=weights_.hidden;
    if (n % 2 || !h || !(weights_.epsilon > 0) || !std::isfinite(weights_.epsilon) ||
        !(weights_.rope_base > 0) || !std::isfinite(weights_.rope_base) ||
        weights_.attention_norm.size()!=n || weights_.ffn_norm.size()!=n ||
        !matrix_size(n,n,weights_.q) || !matrix_size(n,n,weights_.k) ||
        !matrix_size(n,n,weights_.v) || !matrix_size(n,n,weights_.o) ||
        !matrix_size(h,n,weights_.gate) || !matrix_size(h,n,weights_.up) ||
        !matrix_size(n,h,weights_.down)) throw std::invalid_argument("invalid decoder layer weights");
}
bool DecoderLayer::forward(const float* input, float* output) {
    if (!input || !output || cache_.size() == cache_.capacity()) return false;
    const auto n=weights_.width, h=weights_.hidden;
    for (std::size_t i=0; i<n; ++i) if (!std::isfinite(input[i])) return false;
    std::vector<float> norm(n), q(n), k(n), v(n), attn(n), proj(n), residual(n), gate(h), up(h), down(n);
    rms_norm(input, weights_.attention_norm.data(), norm.data(), n, weights_.epsilon);
    const auto matvec = gemv();
    matvec(weights_.q.data(), norm.data(), q.data(), n,n);
    matvec(weights_.k.data(), norm.data(), k.data(), n,n);
    matvec(weights_.v.data(), norm.data(), v.data(), n,n);
    rope_interleaved(q.data(),n,cache_.size(),weights_.rope_base);
    rope_interleaved(k.data(),n,cache_.size(),weights_.rope_base);
    // All scratch allocation has occurred before changing cache state.
    if (!cache_.append(k.data(),v.data())) return false;
    try {
        if (!attention(q.data(),cache_.keys(),cache_.values(),attn.data(),cache_.size(),n)) {
            cache_.rewind(cache_.size()-1); return false;
        }
    } catch (...) {
        cache_.rewind(cache_.size()-1);
        throw;
    }
    matvec(weights_.o.data(),attn.data(),proj.data(),n,n);
    for (std::size_t i=0;i<n;++i) residual[i]=input[i]+proj[i];
    rms_norm(residual.data(),weights_.ffn_norm.data(),norm.data(),n,weights_.epsilon);
    matvec(weights_.gate.data(),norm.data(),gate.data(),h,n);
    matvec(weights_.up.data(),norm.data(),up.data(),h,n);
    silu_multiply(gate.data(),up.data(),gate.data(),h);
    matvec(weights_.down.data(),gate.data(),down.data(),n,h);
    for (std::size_t i=0;i<n;++i) output[i]=residual[i]+down[i];
    return true;
}
}

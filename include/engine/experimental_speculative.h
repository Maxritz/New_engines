#pragma once
#include "engine/speculative.h"

namespace engine::cpu {
// Explicitly approximate, opt-in rejection sampling experiment. Acceptance uses
// the normal double-precision target softmax; on rejection AVX2/FMA uses a
// polynomial FP32 exponential to build residual weights with FP64 summation.
// This changes the residual distribution and is NOT an exact sampler. When
// the estimated residual mass is <= 1e-3 (or without AVX2/FMA), scalar FP64
// residual computation is used; this threshold does not bound sampling error.
// `q` must be the actual normalized distribution used to draw token. The two
// uniforms must be independent and in [0,1). Non-finite logits are rejected.
// This function is not used by production schedulers or model inference.
struct ExperimentalSpeculativeDecision {
    SpeculativeDecision decision;
    bool approximate_residual; // true only for a rejected AVX2 approximate draw
    double residual_mass;       // 0 on acceptance; approximate when flagged
};
ExperimentalSpeculativeDecision experimental_speculative_logits_decision(
    const std::vector<float>& logits, const std::vector<double>& q,
    std::int32_t token, double accept_u, double replacement_u);
}

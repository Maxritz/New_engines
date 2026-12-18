#pragma once
#include "engine/speculative.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::cpu {
// Stable scalar FP64 softmax statistics; empty state is the identity. This
// reduces chunks without materializing probabilities. Finite logits only.
struct SoftmaxState { double maximum; double sum; std::size_t count; };
// Validate and find the maximum of a nonempty finite logit vector, using
// runtime-dispatched AVX2 where available and scalar fallback otherwise.
float finite_max_logits(const float* logits,std::size_t count);
SoftmaxState softmax_chunk(const float* logits,std::size_t count);
SoftmaxState merge_softmax(SoftmaxState a,SoftmaxState b);
SoftmaxState online_softmax(const std::vector<float>& logits,std::size_t chunk_size=4096);
// Optional AVX2 finite-check/max reduction with scalar FP64 exp and sums.
// Runtime-dispatched; uses the scalar implementation on unsupported CPUs.
SoftmaxState online_softmax_avx2(const std::vector<float>& logits,std::size_t chunk_size=4096);

// Immutable normalized-probability snapshot. Validation and (if required)
// copy happen at construction, not during acceptance; use the same snapshot to
// actually draw the proposal. Input probabilities must sum to one within 1e-9.
class PreparedProposal {
public:
    explicit PreparedProposal(std::vector<double> weights);
    std::size_t size() const {return weights_.size();}
    const std::vector<double>& weights() const {return weights_;}
    double total() const {return total_;}
private:
    std::vector<double> weights_;
    double total_;
};
// Philox4x32-10 reference permutation, deterministic, not cryptographic.
std::array<std::uint32_t,4> philox4x32_10(std::array<std::uint32_t,4> counter,
                                        std::array<std::uint32_t,2> key);
// 52-bit midpoint-mapped uniform strictly inside (0,1), deterministic for the
// tuple. Unique counters and separate keys for other uses are the caller's
// responsibility; distinct tuples do not prove statistical independence.
double philox_uniform_open(std::uint64_t seed,std::uint64_t stream_id,std::uint64_t index);
// Stateless Gumbel-Max residual sampler. Throws if positive residual mass is
// zero. Every (seed, stream_id, token_index) tuple must be unique across draws;
// the caller owns domain separation and must not reuse counters. Finite random
// resolution, FP rounding and libm implementations mean this is not bitwise
// equivalent to inverse-CDF sampling or exact real arithmetic.
std::int32_t residual_gumbel(const std::vector<double>& target,
    const PreparedProposal& proposal,std::uint64_t seed,std::uint64_t stream_id);
// Opt-in single-decision experiment on real next-token logits. Acceptance reads
// only the proposed entry of an already prepared proposal; rejection scans the
// whole proposal and uses Philox/Gumbel-Max, with no residual vector. The
// acceptance uniform must be independent of the draft draw and Gumbel stream.
// This is NOT wired into the default scheduler. Different softmax reduction,
// RNG and FP rounding can change outputs or decisions at boundary values.
SpeculativeDecision gumbel_logits_decision(const std::vector<float>& logits,
    const PreparedProposal& proposal,std::int32_t token,double accept_u,
    std::uint64_t seed,std::uint64_t stream_id,std::size_t chunk_size=4096);
}

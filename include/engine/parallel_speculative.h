#pragma once
#include "engine/sampling_primitives.h"
#include "engine/thread_pool.h"

namespace engine::cpu {
// Opt-in one-sequence acceptance verification over already-computed target
// logits. `prefix_logits` predicts draft[0]; flat target logits contain one
// vocabulary-sized row *after* each draft token, so row i-1 predicts draft[i]
// and row K-1 predicts the bonus. `proposals[i]` must be the actual normalized
// law used to draw draft[i]. Uniforms must be mutually independent and
// independent of draft sampling. `final_uniform` is used for the first rejected
// residual or (if all accepted) target bonus. Acceptance rows, including unused
// suffix decisions, are evaluated in parallel; only the first rejection is returned.
// Invalid/non-finite speculative suffixes may therefore throw even if a serial
// verifier would have rejected earlier. Rejection uses two inverse-CDF passes
// with no vocabulary-sized residual allocation; FP rounding still applies.
// No model state is modified here.
// ThreadPool is caller-owned, single-submitter and must not be nested or used
// concurrently; model and pool must not be used concurrently. Consistent
// floating-point environments across worker threads are required. This does
// not parallelize target forward and is not a claimed end-to-end speedup.
struct ParallelSampledDecision {std::size_t accepted;std::int32_t next_token;};
ParallelSampledDecision parallel_sampled_decisions(
    const std::vector<float>& prefix_logits,const std::vector<float>& flat_logits,
    const std::vector<std::int32_t>& draft,const std::vector<PreparedProposal>& proposals,
    const std::vector<double>& acceptance_uniforms,double final_uniform,ThreadPool& pool);

// Perform one causal target prefill and call the parallel acceptance primitive.
// Returns the correction/bonus uncommitted; rewinds target to the accepted
// prefix. On failure rewinds to the initial position. Caller owns stops, RNG
// generation, proposal provenance, context bounds and thread safety. Observer
// side effects caused by target prefill cannot be rolled back.
SampledVerification verify_sampled_draft_parallel(LlamaModel& model,
    const std::vector<std::int32_t>& draft,const std::vector<float>& prefix_logits,
    const std::vector<PreparedProposal>& proposals,const std::vector<double>& acceptance_uniforms,
    double final_uniform,ThreadPool& pool);
}

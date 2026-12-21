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
// suffix decisions, may be evaluated in parallel; workers stop when they can
// no longer affect the earliest rejection or invalid row. Only the first rejection
// is returned. Non-finite acceptance rows are reported in draft order; an invalid row after
// an earlier rejection is ignored. Shape, token, proposal and uniform validation
// still covers the entire draft up front. Rejection uses two inverse-CDF passes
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
// Complete opt-in default-sequence step using the parallel verifier. Same
// provenance, tokenizer, context, sampling and rollback requirements as
// speculative_depth_step; the caller-owned pool has the restrictions above.
// Proposal snapshots take ownership of the sampled distributions, avoiding a
// second vocabulary-sized copy. The final proposed draft token is decoded only
// if accepted, avoiding an unnecessary forward on rejection. Observer call
// order/count therefore differs from the serial step. Not integrated into the
// stream scheduler.
SpeculativeStep speculative_depth_step_parallel(LlamaModel& target,LlamaModel& draft,
    std::vector<float>& target_logits,std::vector<float>& draft_logits,
    std::size_t max_draft,const std::vector<std::int32_t>& stop_tokens,
    std::mt19937_64& rng,ThreadPool& pool);

// Bounded multi-step generation, with a hard maximum on committed output tokens.
// The entire call is transactional on error: positions, caller logits and RNG
// revert to their entry state. Observer/host side effects cannot be undone.
// A zero token budget is a no-op. The caller must choose a budget and context
// that accommodate speculative suffixes; on stop, the stop token is committed.
// This remains single-sequence and plain-softmax; pool and tokenizer contracts
// are identical to speculative_depth_step_parallel.
struct ParallelGeneration {
    std::vector<std::int32_t> tokens;
    std::size_t accepted = 0;
    std::size_t steps = 0;
    bool stopped = false;
};
ParallelGeneration speculative_generate_parallel(LlamaModel& target,LlamaModel& draft,
    std::vector<float>& target_logits,std::vector<float>& draft_logits,
    std::size_t max_tokens,std::size_t max_draft,const std::vector<std::int32_t>& stop_tokens,
    std::mt19937_64& rng,ThreadPool& pool);

// Cross-stream stochastic step: draft proposals are produced across streams,
// then one ragged layer-major target forward evaluates all draft depths and
// sequences together. Accepted prefixes are committed; corrections/bonuses
// are decoded across active streams. Requires the same proposal, tokenizer,
// exclusive model/pool, RNG and observer contracts as the existing APIs.
// All positions, input logits and RNG roll back on error. Batched target
// arithmetic and random draw order may differ from other paths. Full draft
// must fit context even when an early proposal would reject. No speedup promised.
std::vector<SpeculativeStep> speculative_stream_step_fused(LlamaModel& target,
    LlamaModel& draft, std::vector<SpeculativeStream>& streams,
    std::size_t max_draft, const std::vector<std::int32_t>& stop_tokens,
    std::mt19937_64& rng, ThreadPool& pool);

// Bounded version of the fused step; same grouping, budgets and transactional
// guarantees as speculative_generate_streams. Uses the caller-owned pool.
std::vector<StreamGeneration> speculative_generate_streams_fused(LlamaModel& target,
    LlamaModel& draft, std::vector<SpeculativeStream>& streams,
    const std::vector<std::size_t>& budgets, std::size_t max_draft,
    const std::vector<std::int32_t>& stop_tokens, std::mt19937_64& rng, ThreadPool& pool);

}

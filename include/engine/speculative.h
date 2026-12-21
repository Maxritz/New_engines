#pragma once
#include "engine/llama_model.h"
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace engine::cpu {
// Greedy draft validation across independent sequences. `next_logits` must be
// the target model's full logits after the sequence's current committed prefix,
// with identical sampling/penalty settings. It is the caller's responsibility
// to track logits provenance, EOS, stop strings, tokenization and scheduling.
struct GreedyDraft {
    std::uint64_t sequence_id;
    std::vector<std::int32_t> tokens;
    std::vector<float> next_logits;
};
struct GreedyVerification {
    std::size_t accepted;             // prefix of draft tokens actually committed
    std::int32_t next_token;          // target argmax following the accepted prefix
    std::vector<float> next_logits;   // target logits following that same prefix
};
// Batched across sequences, serial across draft positions (not parallel target
// verification). Each matching draft token is committed. A mismatch stops that
// sequence; the correction token is returned but NOT committed. For an empty or
// wholly accepted draft, next_token is the target bonus token and NOT committed.
// Argmax ties select the lowest token ID. This is greedy only, not rejection
// sampling and not a claim of distribution-preserving stochastic decoding.
// All entries must have distinct existing IDs and valid tokens/logits; empty
// batch is rejected. If any exception occurs, every affected sequence is rewound
// to its entry position. Observers may have external side effects and cannot be
// rolled back. Caller must not modify model/scheduler concurrently or queue
// conflicting work. This API does not check model-specific EOS or stop rules.
std::vector<GreedyVerification> verify_greedy_drafts(LlamaModel& model,
                                                     const std::vector<GreedyDraft>& drafts);
// Verify one default-sequence draft using layer-major causal prefill over all
// draft positions. `next_logits` is the target output for the existing prefix.
// Commits only the matching prefix; the correction/bonus token is not committed.
// Draft (including rejected suffix) must fit the remaining context. On error,
// the default sequence is rewound to its starting position. Empty drafts are
// allowed. Caller handles EOS/stop criteria and must ensure prefix-logit provenance.
// Batched arithmetic can round differently than serial decode and can change an
// argmax near a tie; this is greedy verification with batched target semantics,
// not exact stochastic rejection sampling or a guaranteed speedup.
GreedyVerification verify_greedy_draft_batched(LlamaModel& model,
    const std::vector<std::int32_t>& draft,const std::vector<float>& next_logits);
// Depth-batched verification for several continuous sequences. Each request
// uses a separate causal prefill; requests are processed serially, NOT fused
// into a cross-sequence target batch. All requests roll back on any exception.
// Same prefix-logit, context, EOS, non-reentrancy and rounding caveats as above.
std::vector<GreedyVerification> verify_greedy_drafts_batched_depth(LlamaModel& model,
    const std::vector<GreedyDraft>& drafts);
// A bounded proposal tree: parent is tree_root for a root child, otherwise an
// earlier node index. Siblings must have distinct token IDs.
inline constexpr std::size_t tree_root = static_cast<std::size_t>(-1);
struct GreedyTreeNode { std::size_t parent; std::int32_t token; };
struct GreedyTreeVerification {
    std::vector<std::size_t> accepted_nodes; // committed path, node indices
    std::int32_t next_token;                 // correction/bonus, uncommitted
    std::vector<float> next_logits;
};
// Follow matching children using serial target decode, committing only the
// greedy path. This accepts arbitrary tree proposals but is NOT parallel tree
// attention, EAGLE, stochastic verification or a throughput optimization.
// All paths must fit context; maximum 4096 nodes. Logits must correspond to
// the model's current default sequence. No EOS/stop handling: caller must trim
// its tree appropriately. On error position is rewound; observer side effects
// cannot be rolled back. Model is not reentrant.
GreedyTreeVerification verify_greedy_tree_serial(LlamaModel& model,
    const std::vector<GreedyTreeNode>& nodes,const std::vector<float>& next_logits);

// A single speculative rejection-sampling decision on normalized target p and
// draft q. `token` must actually have been sampled from q. accept_u and
// replacement_u must be independent uniform values in [0,1), also independent
// of token. On rejection the replacement follows normalized max(p-q,0).
struct SpeculativeDecision { bool accepted; std::int32_t token; };
SpeculativeDecision speculative_sample_decision(const std::vector<double>& p,
    const std::vector<double>& q,std::int32_t token,double accept_u,double replacement_u);
// Equivalent rejection decision from finite target logits and normalized q.
// Uses a stable full-vocabulary partition sum but does not materialize target
// probabilities unless rejected. Double-precision rounding may differ at a
// threshold boundary; no approximate activation or FP16 policy is implied.
SpeculativeDecision speculative_sample_logits_decision(const std::vector<float>& logits,
    const std::vector<double>& q,std::int32_t token,double accept_u,double replacement_u);
// Full-logit, single-default-sequence stochastic verifier. proposal_probs[i]
// is the actual draft distribution conditional on the original prefix and
// preceding draft tokens, and draft[i] was sampled from it. target_next_logits
// and all subsequent target logits describe the exact desired target sampling
// policy (this function applies softmax, not temperature/top-k/penalties).
// accept_uniforms[i] and final_uniform must be mutually independent uniform
// values in [0,1), independent of proposal sampling. On rejection final_uniform
// samples the residual; on full acceptance it samples the target bonus. Returns
// the correction/bonus uncommitted. Caller must handle EOS/stops and commit it.
// Batched target arithmetic may differ from serial. Full draft must fit context;
// errors rewind the default sequence. This is not a drafter or scheduler.
// State for one live sequence in two models whose token IDs are compatible.
// Both caches must represent the identical committed token prefix, and logits
// must be the next-token outputs of their respective models at that prefix.
struct SpeculativeStream {
    std::uint64_t sequence_id;
    std::vector<float> target_logits;
    std::vector<float> draft_logits;
};
struct SpeculativeStep {
    std::vector<std::int32_t> tokens; // committed output, including correction/bonus
    std::size_t accepted;
    bool stopped;                    // last token is in stop_tokens
};
// One stochastic generation step across streams, using the draft model as an
// actual sampler and batching each depth across sequences in both models.
// Each model evaluates depth positions serially; this is cross-sequence fused
// decode, NOT a single parallel-across-depth speculative target evaluation.
// Plain-softmax sampling only. Distinct model instances and unique existing IDs
// are required. Seeded PRNG is copied and advanced only on success. Caller must
// ensure matching vocabularies/token semantics, prefix provenance, sufficient
// context (up to max_draft+1 tokens), and no concurrent model operations.
// Stop tokens terminate each stream immediately and are committed. On errors,
// all involved model positions and input stream states are restored; observer
// side effects cannot be undone. No throughput improvement is guaranteed.
std::vector<SpeculativeStep> speculative_stream_step(LlamaModel& target,
    LlamaModel& draft, std::vector<SpeculativeStream>& streams,
    std::size_t max_draft, const std::vector<std::int32_t>& stop_tokens,
    std::mt19937_64& rng);

// Bounded multi-step cross-stream generation. budgets[i] limits committed
// tokens for streams[i]; zero-budget streams remain unchanged. Each round
// groups active streams by min(max_draft, remaining-1), in order of the first
// stream in each group, and calls speculative_stream_step for each group.
// Thus decoding is fused across streams at each depth, not across draft depth.
// RNG ordering is defined by this grouping, not by independent serial streams.
// Results correspond to input order; stop tokens are committed. All sequence
// positions, stream logits, and RNG roll back on failure, except external
// observer side effects. Same tokenizer, plain-softmax, context and exclusive
// model-use requirements as speculative_stream_step. No speedup is implied.
struct StreamGeneration {
    std::vector<std::int32_t> tokens;
    std::size_t accepted = 0;
    std::size_t steps = 0;
    bool stopped = false;
};
std::vector<StreamGeneration> speculative_generate_streams(LlamaModel& target,
    LlamaModel& draft, std::vector<SpeculativeStream>& streams,
    const std::vector<std::size_t>& budgets, std::size_t max_draft,
    const std::vector<std::int32_t>& stop_tokens, std::mt19937_64& rng);

// A default-sequence, depth-batched end-to-end speculative step. The caller
// supplies next logits for matching, already-prefilled prefixes and compatible
// token semantics. Both models and the RNG advance only on success. Plain
// softmax only; caller must reserve max_draft+1 context positions. Full draft
// verification uses target prefill, whose rounding can differ from serial
// target decode. No speedup is guaranteed. Handles token stops, not strings.
SpeculativeStep speculative_depth_step(LlamaModel& target, LlamaModel& draft,
    std::vector<float>& target_logits, std::vector<float>& draft_logits,
    std::size_t max_draft, const std::vector<std::int32_t>& stop_tokens,
    std::mt19937_64& rng);

struct SampledVerification {
    std::size_t accepted;
    std::int32_t next_token;
    std::vector<float> next_logits;
};
SampledVerification verify_sampled_draft_batched(LlamaModel& model,
    const std::vector<std::int32_t>& draft,const std::vector<float>& target_next_logits,
    const std::vector<std::vector<double>>& proposal_probs,
    const std::vector<double>& accept_uniforms,double final_uniform);
}

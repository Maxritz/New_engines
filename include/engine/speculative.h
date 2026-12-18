#pragma once
#include "engine/llama_model.h"
#include <cstddef>
#include <cstdint>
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
}

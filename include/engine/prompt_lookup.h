#pragma once
#include "engine/llama_model.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::cpu {
// Bounded, greedy-only prompt lookup. This is not native MTP, EAGLE, a tree
// verifier, or a stochastic decoder. Defaults preserve serial decode rounding.
struct PromptLookupOptions {
    std::size_t min_ngram=2, max_ngram=8, max_draft=8, search_tokens=4096;
    // Uses existing depth-batched full-logit verification; rounding can change
    // later greedy decisions compared with serial decoding. Opt-in only.
    bool batched_verify=false;
};
// Experimental per-depth empirical throughput governor. Construct with the
// maximum proposal depth (0..64). Each choice 0..max is explored initially and
// every 32 subsequent choices; otherwise the highest observed committed tokens
// per elapsed nanosecond wins. No cross-request/global state or speed guarantee.
class PromptLookupGovernor {
public:
    explicit PromptLookupGovernor(std::size_t max_depth);
    std::size_t choose();
    void observe(std::size_t depth,std::size_t committed,std::uint64_t elapsed_ns);
    std::size_t max_depth() const { return samples_.size()-1; }
    std::uint64_t observations(std::size_t depth) const;
private:
    struct Sample {long double tokens=0,ns=0;std::uint64_t count=0;};
    std::vector<Sample> samples_;
    std::size_t choices_=0;
};
// Find the most recent earlier match of the longest available suffix and copy
// its existing continuation. Both match length and search window are bounded;
// no speculative extension beyond the supplied history is invented.
std::vector<std::int32_t> prompt_lookup_draft(const std::vector<std::int32_t>& history,
    const PromptLookupOptions& options,std::size_t depth);
struct PromptLookupResult {
    std::vector<std::int32_t> tokens;
    std::size_t proposed=0,accepted=0,steps=0,verification_calls=0;
    bool stopped=false;
};
// Generate at most max_tokens, including a committed stop token. `history` and
// `next_logits` must describe the target's current default sequence, and its
// position must equal history.size(); the caller is responsible for content and
// tokenizer provenance. Full budget must fit remaining model context. On any
// exception the position, history, logits and governor revert; observer and
// cache I/O side effects cannot be rolled back. Model is non-reentrant.
// With batched_verify=false each token uses normal decode: same greedy token
// and logit arithmetic as serial decode. With batched_verify=true rejected KV
// is rewound and verifier arithmetic can differ; no exact parity is promised.
// Stop token list is explicit; strings/sampling penalties are caller-owned.
PromptLookupResult prompt_lookup_generate(LlamaModel& model,std::vector<std::int32_t>& history,
    std::vector<float>& next_logits,std::size_t max_tokens,
    const std::vector<std::int32_t>& stop_tokens,const PromptLookupOptions& options={},
    PromptLookupGovernor* governor=nullptr);
}

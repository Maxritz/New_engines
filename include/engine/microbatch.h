#pragma once
#include "engine/llama_model.h"
#include <cstddef>
#include <deque>
#include <unordered_set>
#include <vector>

namespace engine::cpu {
// Caller-driven bounded FIFO; not thread-safe. The model must outlive this
// scheduler and queued sequences must not be removed/reset by another caller.
// At most one token per sequence may be queued. Enqueue rejects a full queue.
// flush() runs up to max_batch tokens immediately, never waits for a full batch,
// and returns results in FIFO order. If decode fails the queue is unchanged.
class MicrobatchScheduler {
public:
    struct Result { std::vector<SequenceToken> requests; std::vector<std::vector<float>> logits; };
    MicrobatchScheduler(LlamaModel& model, std::size_t max_pending, std::size_t max_batch);
    MicrobatchScheduler(const MicrobatchScheduler&) = delete;
    MicrobatchScheduler& operator=(const MicrobatchScheduler&) = delete;
    void enqueue(SequenceToken request);
    bool cancel(std::uint64_t sequence_id);
    Result flush();
    std::size_t pending() const { return pending_.size(); }
private:
    LlamaModel& model_;
    std::size_t max_pending_, max_batch_;
    std::deque<SequenceToken> pending_;
    std::unordered_set<std::uint64_t> ids_;
};
}

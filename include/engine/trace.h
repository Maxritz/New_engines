#pragma once
#include <array>
#include <chrono>
#include <cstdint>

namespace engine::cpu {
// FfnFused can represent overlapping gate/up wall time; it is not additive
// with PoolWait, and does not imply activation fusion. MoeRoutingNested and
// both MoeExpert* entries are nested in FfnFused. ExpertCritical is the sum
// of per-invocation maximum worker matrix-call wall intervals, not a pure math
// or exact critical-path measurement; ExpertWorkerSum includes overlapping
// worker wall intervals and must not be added to elapsed time.
enum class TraceOp : std::size_t { Embed, Query, Key, Value, Attention, AttnOut, Gate, Up, Down, Head, Rope, FfnFused, ActivationPack, QkvFused, Scratch, Norm, PoolWait, MoeRoutingNested, MoeExpertCriticalNested, MoeExpertWorkerSumNested, Count };
struct TraceEntry { std::uint64_t calls=0, nanoseconds=0, weight_bytes=0; };
struct Trace {
    std::array<TraceEntry,static_cast<std::size_t>(TraceOp::Count)> entries{};
    // Number of active general-top-k experts by routed token count (1, 2,
    // 3, 4, >=5). Collected only while tracing, before worker dispatch;
    // specialized two-expert path is not included.
    std::array<std::uint64_t,5> moe_expert_batch_histogram{};
    std::uint64_t moe_routed_slots=0;
    void clear() { entries={}; moe_expert_batch_histogram={}; moe_routed_slots=0; }
};
// Optional single-thread, wall-clock scope. The trace object must outlive scopes.
class TraceScope {
public:
    TraceScope(Trace* trace,TraceOp op,std::uint64_t bytes=0):trace_(trace),op_(op),bytes_(bytes) {
        if(trace_) start_=std::chrono::steady_clock::now();
    }
    ~TraceScope() {
        if(trace_) {
            auto& e=trace_->entries[static_cast<std::size_t>(op_)];
            ++e.calls; e.weight_bytes+=bytes_;
            e.nanoseconds+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start_).count();
        }
    }
    TraceScope(const TraceScope&)=delete;
    TraceScope& operator=(const TraceScope&)=delete;
private:
    Trace* trace_; TraceOp op_; std::uint64_t bytes_; std::chrono::steady_clock::time_point start_{};
};
}

# RUN-077: CPU split experts and automatic draft lookahead

## Use

Both features are **opt-in** on the target's file-backed CPU path:

```cpp
using namespace engine::cpu;
// split_hidden must be between zero and the expert intermediate width and
// aligned to the down-weight quantization block. Zero keeps experts whole.
CpuExpertOffload options{512ull << 20, false, split_hidden, true};
LlamaModel target(target_path, context, resident_weight_limit, options);
LlamaModel draft(draft_path, context, draft_weight_limit);
// Use existing speculative_depth_step[_parallel], speculative_stream_step,
// speculative_stream_step_fused, or their generation wrappers. When draft
// and target have matching MoE layer/expert counts, draft routes automatically
// produce target-cache hints. Tokenizer/prefix compatibility is still the
// caller's responsibility. Hints never replace target routing.
```

The original constructors and unsplit paths are unchanged. `split_hidden` is a fixed caller-selected split, not an automatically determined optimum; invalid widths are rejected. A split applies to all supported MoE layers. Quantized down weights require column boundaries aligned to their GGUF block (32 for Q4_0/Q5/Q8/IQ4_NL, 256 for K formats; F32/F16 are element-aligned). Gate/up are projected for each intermediate segment; the corresponding block-aligned down columns are projected separately and summed. This is a MoEpic-inspired CPU implementation, not a port of its GPU code. Independent floating-point partial sums **can change logits and sampling decisions** relative to the unsplit kernel, so it is off by default and must be evaluated on the intended model and workload.

Top gate/up rows and top down-column fragments receive priority in the bounded logical byte-range cache. Ordinary bottom entries are evicted before top entries; an ordinary insert cannot evict a priority entry. Priority entries are still LRU-evictable by other priority entries and are not guaranteed resident. Prefill streaming does not populate/promote the cache. While each expert's top is processed, a background hint may load its bottom gate/up rows. There can be one such task per active worker; hints may fail or be evicted, and exact demand reads provide the fallback. Down column fragments are assembled row by row, so they can require many reads and temporary allocations. The budget limits logical retained bytes only; returned copies, transient slices, thread stacks, allocator overhead, other tensors, KV and OS page cache are additional. The file must remain immutable for the model lifetime.

`draft_lookahead=true` temporarily multiplexes the draft's existing route observer while draft proposals are decoded, preserving the observer and propagating its exceptions. Up to 64 distinct expert IDs per layer event are synchronously hinted into the target cache; hint errors are ignored. If MoE layer/expert counts differ or the draft has no experts, hints are skipped. Matching counts do **not** prove semantically aligned routing, and low alignment or excess hints can hurt performance. In serial depth speculation the existing optimization can defer decoding the final proposal, so no route exists to hint for that deferred token. Cache/observer side effects cannot be rolled back, but target and draft inference rollback semantics remain unchanged. This is a bounded per-event scheduler, not Specter's full lookahead buffer, adaptive governor, quantized draft creation, or its complete prefetch/eviction algorithm.

## Validation

- Release CTest 19/19; selected scalar tests 3/3; selected ASan/UBSan tests 3/3 with leak detection disabled. Raw records: `docs/evidence/run77/`.
- Synthetic 2-expert Llama and 8-expert Llama/Qwen fixtures: split points 1/4/7 of hidden width 8; cache budgets 0 and 1 MiB; 1/2/4 worker threads; default prefill/decode and continuous/ragged sequences. Full logits and KV agree with unsplit within absolute `1e-4`. Priority-cache eviction and wrong-hint fallbacks are separately tested. Matrix-level split tests cover all supported quantized expert formats using synthetic weights.
- Seeded fused multi-stream, serial and parallel depth speculation compare lookahead on/off, including split+lookahead: tokens, acceptance, logits, RNG and tested KV match. Tests also cover existing route-observer restoration and exception rollback and topology mismatch fallback.
- In a separate four-stream/four-tick synthetic Qwen-style fixture, all 4,096 logits were finite; split versus unsplit maximum absolute difference was **5.96e-8**, with 309 non-bit-identical floats. This is not evidence for a real model.
- Split trial process medians, whole/split/split/whole: **0.592 / 2.950 / 2.454 / 0.528 ms/workload**. Fused speculative lookahead trial medians, off/on/on/off: **1.275 / 1.445 / 1.332 / 1.683 ms/workload**. Same 8-expert synthetic model, shared two-vCPU VM, warm OS page cache. The split trial regressed; lookahead samples overlap. These are not cold-SSD, constrained-RAM, real-model, or requested-hardware measurements. No speedup is established.

## Remaining gaps

This does not implement MoEpic's per-layer adaptive fixed-point cache/split optimizer or LCP frequency/recency replacement, automatic choice of split, a trained or quantized draft, Specter's lookahead-aware eviction/governor, GPU VRAM placement or asynchronous PCIe DMA. The synchronous draft hints and per-worker split threads can be expensive. Benchmark on representative real models with full-logit/KV and quality checks, controlled memory pressure and target hardware before enabling either feature. No 50 ms result, ROCm/gfx1031 support, or llama.cpp comparison is claimed.

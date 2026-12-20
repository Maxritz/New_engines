# RUN-063: routed-expert work scheduling and bounded generation

## Routed-expert change

The general top-k MoE path previously sorted experts by routed-token count and statically assigned them to worker bins. It now sorts by the same count but lets workers dynamically claim nonempty experts from an atomic queue. Each expert writes distinct routed slots and the final per-token accumulation order is unchanged. This removes static-bin stragglers without dropping experts, changing model weights/precision, quantizing activations, or approximating routing. The two-expert specialized path is unaffected. Thread scheduling can vary; observer use and floating-point environment restrictions are unchanged.

## Exact workload comparison

On the same Qwen3 0.6B MoE Q4_K_M model as RUN-056/062, full SHA-256 `4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`, `moe_schedule_bench` performs four independent streams × four ticks, two threads, full logits and FP32 KV. Model loading, sequence reset and full-logit hashing are outside the timed interval. The benchmark retains all outputs until the timer stops. Eight rounds per process, first discarded; process order baseline/candidate/candidate/baseline. No tracing. Shared 2-vCPU Intel Xeon KVM, not physical Zen 3.

| Process | Median of 7 measured rounds |
|---|---:|
| Baseline 1 | 631.767 ms |
| Candidate 1 | 552.248 ms |
| Candidate 2 | 563.685 ms |
| Baseline 2 | 615.986 ms |

Median of process medians: **623.877 → 557.967 ms**, approximately **10.6% lower** in this small noisy trial. This is not the 50 ms target and is not a universal speedup claim. All per-round data and FNV checksums are in `evidence/run63/moe-dynamic-trial.txt`.

A separate baseline/candidate run wrote all 16 × 151,936 = 2,430,976 output logits from the warmup workload. `cmp` reported byte-for-byte equality (9,723,904 bytes each); both SHA-256 digests are `864fcdee451c48424bfbde8b60fb833b330ad8dc01f5f2d5ac3434df34f5665e`. Files are generated build artifacts, not committed. This is a stronger check than the timed trial's hashes but covers only that deterministic workload, not every model, input, architecture or exceptional value. Independent F32 oracle results in RUN-056 concern the prior implementation, not this particular scheduling change.

## Complete bounded generation

`speculative_generate_parallel` now repeatedly invokes the integrated parallel step up to a requested output-token budget, commits stop tokens and reports accepted count and step count. The entire call rolls model positions, caller logits and RNG back on failure, including failures after earlier successful steps. External observer effects cannot be rolled back. A zero budget is a no-op. It is opt-in, single-sequence and plain-softmax; it is not wired into the continuous-stream scheduler. Caller must ensure compatible tokenizers/prefixes, sufficient context, consistent FP environments and exclusive model/pool access. Test cases cover serial multi-step equivalence, zero budget, stop and failure after partial progress.

The end-to-end generation benchmark now calls this bounded API, including its transaction bookkeeping. On Tiny-LLM Q6_K target and Q3_K_M draft, medians across five measured rounds were target-only **0.934**, serial speculative **2.785**, and parallel speculative **2.728 ms/token**, with 16 output tokens per generation. The speculative modes used identical seeds and matched full output histories, final logits and RNG; target-only paths differ. Includes draft, preparation, verification, correction and both commits; excludes loading, reset and common-prefix prefill. Raw data and per-round acceptance: `generation-final.txt`. These two models are quantizations of the same base; no end-to-end speculative speedup over target-only has been demonstrated.

## Verification and remaining limits

Release CTest **18/18**; selected forced-scalar **2/2** and ASan/UBSan **2/2** (leak detection disabled). Synthetic top-k MoE comparisons exercise 2, 3, 4 and 7 worker threads, all fixture KV layers and varied prefix sizes; real Tiny-LLM serial/parallel step comparison includes 120 trials, all-layer KV and rollback. See `evidence/run63/*-final.txt`.

The 50 ms target remains unmet, and the exact workload above is a single-model, single-host test. Real speculative speedup, continuous multi-stream integration, complete chat/tool and multimodal support, comprehensive pruning, and target-hardware validation remain unfinished.

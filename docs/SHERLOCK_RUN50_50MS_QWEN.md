# RUN-050: toward 50 ms for the Qwen four-stream workload

## Result

**The 50 ms target is not met.** This run improves two exact FP32-activation scheduling bottlenecks, but measurements remain hundreds of milliseconds on the shared 2-vCPU Intel Xeon KVM host. The result depends substantially on host load. The task is the same one described in RUN-049: Qwen3 MoE GGUF, four independent streams, four decode ticks each (16 token evaluations), context limit 256, two threads, FP32 KV and all vocabulary logits. It is **not** a single-token latency result.

After the final source rebuild, five measured rounds after two warmups had engine median **533.089 ms** (samples 455.133, 430.848, 565.001, 533.089, 634.019) versus quantized llama.cpp median **420.359 ms** (407.236, 497.589, 470.029, 420.359, 390.582). The final engine median is 10.7× the requested 50 ms; it remains slower than llama.cpp here. An earlier five-round run immediately before a scratch-ownership refactor measured 432.036 vs 403.750 ms, illustrating the substantial observed variance; it is not the final-build result. See `evidence/run50/final-rebuilt-benchmark.txt` and `final-benchmark.txt`. The baseline and llama.cpp use different arithmetic/output handling, so comparisons are performance context, not exact-equivalence claims.

Before the final scratch refactor, an alternating two-pair test compared the RUN-049 baseline executable to the two new optimizations. The two baseline process medians were 547.333 and 592.859 ms; the new process medians were 424.171 and 442.965 ms. Both new runs were faster than their paired baseline. These are only two pairs with two samples each on a noisy machine, and the final source was not rerun in that paired experiment. They support investigating the changes, but do not establish a stable percentage improvement or superiority over llama.cpp. `evidence/run50/baseline-pairs.txt` has all samples and reference timings.

## Changes

1. **Parallel routed experts.** For top-k MoE models with at least eight experts and at least four active experts, workers process disjoint expert ranges using private scratch. Each selected routing slot is written by its one assigned expert; final accumulation remains in the original per-token routing order. The thread pool is not called recursively. Models with fewer experts, one thread, or fewer selected experts retain serial expert scheduling and reused model scratch.
2. **Parallel four-token Q4_K/Q6_K projections.** For FP32 activations, exactly four tokens and AVX2/FMA, medium-sized 1,024–8,191-row projections are partitioned by rows across workers. Each computes the existing batch kernel into a compact private slice, copied to the normal token-major logits/projection stride. Large Q6 heads continue to use RUN-049's direct strided output path. This does not prune logits or weights and does not quantize activations.

Trace comparisons separately tested the expert change (`trace-pairs.txt`) and then the projection change (`attention-pairs.txt`). Their traced categories are nested and timing is affected by instrumentation, but suggest both bottlenecks decreased. Scratch allocation, routing imbalance, thread scheduling and memory contention remain possible overheads. More threads/shapes and other CPUs require independent performance evaluation.

## Validation

- Release CTest 14/14, including the optional real-Qwen tokenizer test. New synthetic 8-expert/top-4 fixtures cover both architectures, mixed continuous batches, KV, rewinds, rollback, and single- versus 2/3-thread execution. Forced-scalar and ASan/UBSan `llama_model_test` also passed (`evidence/run50/ctest.txt`, `scalar.txt`, `asan.txt`).
- Final-source continuous comparison to independently dequantized F32 llama.cpp: 19,751,680 logits, maximum absolute difference 1.90735e-5, zero failures under atol 0.0005 + rtol 0.0002; FP32 KV, no flash (`final-continuous-oracle.txt`).
- Final-source Qwen prefill/decode comparison: 30 cases / 4,558,080 logits, maximum absolute difference 1.00136e-5, zero failures under the same tolerance (`final-prefill-oracle.txt`). These checks establish numerical agreement for the covered inputs, not universal bit identity or production-grade quality.

## Approximate Q8 assessment

A separate, opt-in partial GGML-Q8 activation test on four streams × four ticks compared all 2,430,976 logits with FP32. It changed top-1 in 1 of 16 outputs, with max absolute error 0.905592 and relative RMS error 0.0334513 (`q8-logits.txt`). This is a small fixed-token numerical probe, not an end-to-end language-quality evaluation. The Q6 head and MoE expert activations are not Q8-accelerated by that policy. A separate three-round short benchmark measured the approximate policy at 1087.15 ms median (`q8-benchmark.txt`), slower than the exact measurements, on a different run before the final scratch refactor. It is neither an improvement nor an acceptable replacement for the default exact path.

## Why 50 ms remains challenging

The tied Q6 head alone computes 151,936 × 1,024 dot products for each of 16 token evaluations: about 2.49 billion scalar multiply-accumulate terms for this workload before attention and expert FFNs. Efficient integer/block kernels, cache behavior, hardware vector throughput and scheduling strongly affect actual time; this count is not a formal hardware lower bound. The latest run also shows large timing variation, so a 50 ms claim would require repeated controlled end-to-end measurements on the actual target hardware. Potential next steps include profiling and developing an exact faster Q6 head and Q4_K expert kernels, reducing routing/scratch overhead, and carefully evaluating separate approximate activation or sparsity paths with quality and full-logit checks. The current results do not establish that these steps will reach 50 ms. The earlier full chat, flag-pruning and long-context evaluation gaps remain open.

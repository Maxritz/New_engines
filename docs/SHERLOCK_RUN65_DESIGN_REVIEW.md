# RUN-065: three-perspective design review and measured expert occupancy

This is a **simulated review by three perspectives**, not a transcript of independent agents or human experts. The environment did not provide a sub-agent facility. Three parallel repository investigations examined (A) expert kernels and dispatch, (B) speculative-generation economics, and (C) measurement and correctness. The discussion below records hypotheses and pushback; it does not imply consensus is experimental evidence.

## New diagnostic evidence

Added trace-only general-top-k occupancy counters: active-expert invocations with 1, 2, 3, 4, or at least 5 routed tokens, plus the number of routed slots. The submitting thread collects them before worker dispatch. They do not cover the specialized two-expert path, and a failed call can leave partial diagnostics. `Trace::clear()` resets them. `continuous_focus` reports them. Tracing allocates an occupancy vector and uses wall clocks, so trace timings are **not** promotion benchmarks.

Qwen3 0.6B MoE Q4_K_M, same checksum and four-stream × four-tick workload as RUN-063, two threads, one warmup and four traced rounds on the shared Xeon KVM. All four had the same occupancy:

| Tokens per active expert invocation | Invocations | Share of invocations | Share of routed slots |
|---|---:|---:|---:|
| 1 | 519 | 21.1% | 7.2% |
| 2 | 372 | 15.1% | 10.4% |
| 3 | 359 | 14.6% | 15.0% |
| 4 | 1,207 | 49.1% | 67.4% |
| >=5 | 0 | 0% | 0% |

Total 2,457 active expert invocations and 7,168 routed slots per round; weighted histogram sum matches slots. Inputs are the fixed benchmark token IDs, not a representative traffic sample. Raw data `evidence/run65/occupancy.txt`. Traced elapsed 341–379 ms, MoE wall 120–136 ms, head 90–97 ms. Wall scopes include descheduling and overlap with nested counters; do not sum nested scopes, compare across separate host epochs, or treat them as CPU cycles. The earlier ~550–600 ms figures were collected under different host conditions.

For these weights, one expert has 110,592 bytes of Q4_K gate+up and 104,448 bytes of Q8_0 down weights. From this histogram and current dispatch, the nominal weights traversed by projection calls are ~650 MiB across the workload: Q4 count-3 currently uses a two-token tile plus a one-token pass, and Q8 count-1/2/3 currently uses separate GEMVs while count-4 uses a four-token tile. This is a **logical traversal estimate**, not DRAM traffic: cache reuse, prefetch, loads and compiler code can change physical bytes. It excludes other matrices, activations and output.

## Review / debate

**A — Kernel specialist:** Four-token routing accounts for two thirds of slots, so prioritize the actual four-token expert path rather than yet another singleton GEMV. The existing Q8 four-token two-row/F16C kernel already shares activation loads and retains each row's reduction order. Try dispatching it for ordinary expert batches, rather than just the large-head strided entry point. Then consider offline interleaving of down-projection rows to reduce conversion/load overhead, with a memory budget and fallback. For Q4, target three-token handling only if measured kernel time and whole-model runs justify a new tile.

**C — Reviewer pushes back:** A weight-access estimate is not bandwidth evidence. An expanded or interleaved copy could increase cache misses, load time and memory footprint; a four-token path could be register-pressure bound. Also RUN-057 already rejected a Q4 three-token tile and an exact-order Q8 two-token tile; do not repackage their results as a new win. Profile actual shapes before writing another kernel, and use full-output comparison plus randomized special values/tails.

**A — Response and experiment:** Tested reuse of the existing Q8 two-row/F16C four-token kernel in ordinary `multiply_batch_rows`. Process medians in baseline/candidate/candidate/baseline order were **367.461 / 367.680 / 369.835 / 372.893 ms** (seven measured rounds each). All round full-logit FNV hashes matched. The overlapping outcome is inconclusive, so the dispatch was reverted; no full-logit byte comparison was performed and there is no production speedup claim. Raw samples `evidence/run65/q8-four-trial.txt`. Next distinct kernel experiment should capture representative Q4/Q8 expert matrices and input vectors, benchmark each occupancy separately at realistic hot/cold conditions, and compare separately to the old dispatch before another whole-model trial. Do not infer DRAM savings from nominal traversal bytes.

**B — Generation specialist:** The generation problem needs a different lever: target forward across speculative depth, *and across streams*, rather than just parallelizing acceptance after target logits already exist. Build a ragged causal verification batch keyed by sequence and draft depth, preserve independent KV/position boundaries, and group eligible expert inputs across sequences. Use a genuinely cheaper drafter and compare total latency, not verifier-only time. A microbatch delay may improve occupancy but could worsen user-facing latency.

**A — Pushback:** If prefill batches contain dissimilar prefixes and draft lengths, naive batching could violate causal attention or mix KV. More batch size also changes the benchmark: four streams × four ticks must not secretly become a larger latency budget. And this model's four-token MoE occupancy is already high; more batching is not automatically cheaper. Do not use target logits from wrong prefixes or assume the drafter's probabilities are from the same law as the sampler.

**B — Response:** Prototype as a separate API, not as a replacement: each row carries sequence ID, depth, valid prefix and per-token proposal distribution; gather results in deterministic sequence/depth order, mask causal suffixes, and transactionally rewind each stream to its accepted prefix. Test first against independent serial per-sequence verification, all KV layers, RNG and failure rollback, with mixed depths/stops/rejections, then assess acceptance, draft cost, target cost, queue delay and full request latency. The current parallel generator is single-sequence, plain-softmax, and measured slower than target-only with two similar-sized model quantizations. Without a cheap compatible draft model there is no basis to predict a win.

**C — Measurement specialist:** The 50 ms goal is about 7× below the present ~350 ms samples on this virtualized host; removing even the entire ~90–97 ms observed head scope alone would not close it. Similarly, optimizing one part of the ~120–136 ms MoE scope cannot be assumed to achieve it. Focus on an end-to-end cost model and multiple bottlenecks, while recognizing these wall times include scheduling and are not additive across nested scopes. Use the pinned llama.cpp comparison in the *same* paired session, same input, thread count, KV/output requirements, hardware and timing boundaries; distinguish its quantized-activation arithmetic from exact FP32-activation runs. Do not compare RUN-063 and RUN-065 absolute timings as a speedup.

**B — Pushback:** Strict bit equality to the engine's existing path may reject a mathematically valid floating-point reordering and prevent reaching throughput targets. Separately, approximate activations or pruned routes may offer much more than exact instruction substitution.

**C — Response:** Agree to separate lanes, not silently conflate them. Exact-behavior candidates need bytewise logits for the specified workload, randomized kernel/reference tests, finite/exception and fallback coverage, and KV/rollback tests; an independently dequantized F32 reference measures a different numerical contract. A mathematically equivalent but reordered kernel must explicitly document tolerances, decisions and quality checks rather than claim bit identity. Approximate candidates must be opt-in, separately benchmarked against a controlled reference, and evaluated for distribution/logit drift and task-level quality; the prior activation-Q8 experiment changed top-1 and was slower. Exact and approximate leaderboards cannot share an unlabeled headline.

## Decision and handover

1. Retain occupancy instrumentation; investigate Q4/Q8 microkernels by measured occupancy and realistic weight-cache state before another candidate. New four-token Q8 dispatch failed to establish a win and was removed.
2. Design and implement ragged multi-stream verification with explicit ownership, causal/KV invariants and full-transaction failure tests before performance claims. Find and validate a substantially cheaper compatible drafter.
3. Build same-session paired llama.cpp/engine experiments on the requested hardware, if available, including full logits, matching workloads and arithmetic disclosure. Report sample distributions, not only best results. The current host is not target Zen 3 and no hardware-counter attribution is available.
4. Keep multimodal encoding, real model-specific chat/tool protocol and comprehensive pruning as separate workstreams; none is accomplished by occupancy tracing or this discussion. Pruning requires API-usage and quality/correctness evidence, not just removing slow prototypes.

## Verification

Trace-on and trace-off synthetic MoE outputs match for 1, 2 and 3 threads; the exact histogram weighted sum, slot count and clear behavior are checked. Release CTest **18/18** (`evidence/run65/ctest.txt`); forced-scalar tensor/model tests **2/2** (`evidence/run65/scalar.txt`). The new counters are diagnostics, not a model optimization. The 50 ms target, demonstrated speculative speedup, full multimodal/chat/tool integration and comprehensive pruning remain open.

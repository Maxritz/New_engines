# RUN-039: 3× decode investigation

## Goal and measurement discipline

The requested target is 4 independent streams × 32 decode ticks with logits, FP32 KV and the existing FP32-activation policy. **3× better has not been demonstrated, nor has 10 ms been reached.** Relative to the earlier 43.03 ms unpacked measurement, 3× would be 14.34 ms and 10 ms would be 4.30×. The experiments below used an Intel Xeon 2-vCPU KVM shared VM and Tiny-LLM SHA-256 `9db93f52244f962b30bca9ca685c9aa3d388dfa6645d15eed3144fa5aa61b4af`; results are noisy and not established on Zen 3 or other models. Packed and unpacked are distinct configurations; do not use cross-session medians as controlled speedups.

## 5W1H

- **What:** 128 logits-producing token steps, in 32 synchronous batches of four. No prompt/model load or packing in timed decode. FP32 activations and KV unless explicitly labeled otherwise.
- **Why:** improve end-to-end latency, not merely kernel throughput or admission speed. Maintain logits and KV correctness; no silent precision downgrade.
- **Where:** the Q8_0 vocabulary head is the largest measured operation; gate/up, down projection and an uninstrumented residual also matter.
- **When:** this is a short-context 0–31-token decode, not long-context prefill, a cold-load benchmark, or throughput under a full serving queue.
- **Who:** two CPU execution threads, on a shared virtualized Intel host; caller schedules independent sequences. Different hardware/load may produce different priorities.
- **How:** correct tracing to preserve the actual parallel schedule, rank wall-time contributors, test hypotheses in alternating pairs, validate numerical behavior and retain only supported changes.

## Debugging and Pareto / waterfall

Tracing previously forced the four-sequence gate/up pair to execute serially. This change retains the regular two-worker schedule with or without trace, and measures the pair's **combined wall time** as `FfnFused`; only the caller updates the trace. `PoolWait` is nested in head/FFN and must not be added to them. Trace clocks still perturb execution and can influence scheduling. Fixture tests confirm traced/untraced exact outputs and exercise the parallel traced branch; TSan covers the model test.

Initial schedule-preserving packed-head trace, five measured traced and five untraced rounds: traced median **35.301 ms**, untraced **35.650 ms**. The following are separate medians over those five traced rounds, not an additive decomposition or confidence intervals:

| Stage | Median ms | Approximate share of traced total |
|---|---:|---:|
| Q8 head | 17.590 | 49.8% |
| Parallel gate/up wall | 4.290 | 12.2% |
| FFN down | 1.792 | 5.1% |
| Q, K, V, attention, attention output combined (sum of stage medians) | 1.492 | 4.2% |
| Other / not independently instrumented | ~10.1 | ~28.7% |

The residual includes logits validation/copy, norm, RoPE, setup, return allocation and tracing/noise; it is **not a directly measured single operation**. Summing independent medians is an approximation. The measured pool wait median was 3.560 ms but is already included within outer scopes. Raw: [trace-packed](evidence/run39/trace-packed.txt), [trace-unpacked](evidence/run39/trace-unpacked.txt). A later separate [final trace](evidence/run39/final-trace-packed.txt) drifted substantially (traced 48.303 ms and untraced 41.126 ms), underscoring host variability. Hardware performance counters (`perf`) were unavailable.

**Amdahl check:** using the illustrative 35.301 ms trace, even an infinitely fast head with every other cost unchanged leaves roughly **17.711 ms**. Thus a head-only change cannot reach 10 ms or a 3× improvement from this packed run; it also requires reductions in the rest of the critical path. This is a rough bound on these traced measurements, not a universal hardware limit.

## Fishbone: potential causes and tested evidence

- **Compute / data layout:** packed Q8 head converts and broadcasts weights for four vectors; Q5 gate/up kernels decode quantized weights. Head is the current largest measured stage. A new 16-row AVX-512 head prototype was tested with fallback and exact full-model tolerance, but was slower in 7/8 paired process medians (53.630 → 59.706 ms), so it was **removed**, not shipped. AVX-512 frequency, register pressure or implementation details might explain this, but counters were unavailable; no cause is established. [Raw pairs](evidence/run39/avx512-pairs.txt).
- **Precision:** a **head-only kernel experiment** using Q8 activations on captured real FP32 model hidden states gave median 22.728 ms FP32 → 14.837 ms Q8 over 32 head calls, including Q8 activation packing. It is **not end-to-end inference** and includes two different parallel partition schemes. Of 4,096,000 logits, max absolute difference **0.157602**, RMS **0.023533**, top-1 **125/128**; synthetic teacher-forced NLL delta **−0.000389**. This is not a quality guarantee. The changed top-1 and errors exceed the established FP32 parity target, so it was **not integrated or enabled**. [Experiment source](../bench/head_precision_probe.cpp), [samples](evidence/run39/head-precision.txt).
- **Memory / output:** 4.096 million logits are checked and returned in this workload. A guarded AVX2 non-finite scan plus bulk copy replaces the scalar check-and-copy loop, while scalar remains the fallback. Eight alternating process pairs on the packed 4×32 model: median of untraced process medians **43.773 → 40.698 ms**, paired median delta **−3.430 ms**, 7/8 candidate wins. This is a modest noisy improvement, not 3×. [Raw](evidence/run39/logits-copy-pairs.txt). A separate exact cross-build test matched all **4,096,000 FP32 logits bit-for-bit**; [digest](evidence/run39/cross-build-parity.txt). Non-finite NaN/±infinity fault injection confirms errors and position rollback in tested cases.
- **Synchronization / scheduling:** two pool dispatches per tick include head and gate/up; waiting is measured but nested, and splitting four sequences into smaller batches was slower in RUN-038. Cache setup and FIFO admission do not accelerate an already full four-stream steady-state batch. No new spin loop or concurrency change is claimed.
- **Measurement / environment:** shared VM scheduling, turbo/frequency, tracing and fixed small model can shift medians. More repetitions and a physical target host are required; controlled comparisons must use identical workload, output and precision.
- **Scope / workload:** exact full-vocabulary logits and output copies constrain this target. Sampling-only/top-k APIs or approximate arithmetic could change the problem and quality contract; they cannot be counted as equivalent without explicit agreement and validation.

## Waterfall and PERT: proposed path, not a schedule promise

Sequential gates: (1) fix measurement and establish FP32 oracle, (2) implement candidates, (3) compare both kernels and complete 4×32 workloads, (4) harden on real target hardware and reject regressions, (5) prune any unneeded controls. No benchmark should bypass correctness or silently change arithmetic.

Illustrative **person-day estimates**, not measured task times or a commitment (PERT expected = (optimistic + 4×most-likely + pessimistic)/6):

| Work item | O / M / P | Expected | Depends on |
|---|---:|---:|---|
| A. Repeatable target-host baseline + full oracle | 0.5 / 1 / 2 | 1.08 | target host and fixtures |
| B. Exact Q8 head kernel/layout exploration | 2 / 5 / 10 | 5.33 | A |
| C. Profile and reduce non-head residual / FFN | 2 / 4 / 8 | 4.33 | A |
| D. Combined validation, tails, sanitizers and paired end-to-end tests | 1 / 3 / 6 | 3.17 | B and C |

With B and C genuinely parallel and no rework, illustrative critical path A→B→D is **9.58 person-days**; resource contention, implementation failure, additional hardware and independent-oracle setup can extend it. None of the estimates implies a performance result. Acceptance: predeclared same-host alternating pairs with complete logits and FP32 KV, tail/lifecycle/error cases, scalar fallback, real target CPU and independent reference, plus full setup/memory accounting. If the target requires a different precision or output contract, obtain an explicit decision and separately evaluate corpus-level quality.

## Verification

Release CTest **11/11**, scalar tensor/model tests **2/2**, ASan+UBSan tensor/model tests **2/2** (leak detection disabled) and TSan model test **1/1**. Logs: [run39 evidence](evidence/run39/). Tests cover the exercised fixture, not every model, CPU or failure mode. The existing bounded scheduler and prepared-head sharing changes remain as documented in [RUN-038](SHERLOCK_RUN38_CACHE_MICROBATCH.md).

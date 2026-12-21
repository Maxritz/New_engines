# RUN-074: opt-in MoE scratch and offline projection tuning

## Scope and safeguards

General parallel routed-expert execution can opt into reusing its per-worker input, slot, gate, up and output vectors via `set_moe_scratch_limit(bytes)`. Default zero retains the old allocation path. The configured byte limit covers the summed capacities of those vectors **between calls**, not transient allocations during a call, the worker-vector object/allocator overhead, routing metadata, other scratch, logits or KV. At call completion (also on a propagated exception), excess capacity is discarded; saturating arithmetic prevents the accounting from wrapping. The counters expose current and high-water *retained* capacity, reuse calls and evictions, not a true instantaneous total-memory peak. Changing the limit frees buffers and resets the statistics. This is not a hard total-memory arena, and speculative logits and the specialized two-expert path remain unchanged. The model remains non-reentrant. Thread-count changes are accommodated at the next general parallel MoE call.

`q4_dispatch_tuner` is an offline example of hardware- and shape-specific selection: it checks feature eligibility, demands bitwise agreement over 12 seeded synthetic Q4_K matrices per shape, then measures interleaved alternatives with a warmup. Incompatible or failing candidates fall back. It is not connected to production dispatch, does not establish accuracy over all inputs, and does not test full-model latency. Its `default` means the direct `gemm8_q4_k` comparator, **not** necessarily the engine's actual production dispatch (which may already use F16C). No kernel-selection policy was changed.

## Validation and measurement

- Release CTest 18/18; scalar selected tests 2/2; ASan/UBSan model test passed (leak detection disabled). Raw results are under `docs/evidence/run74/`.
- Both synthetic MoE architectures, 2/3/4 workers, varying batches, KV contents, reuse, one-byte eviction and disabled fallback compared against the original route. A four-stream synthetic full-logit binary dump matched byte-for-byte; hashes are recorded in `full-logit-sha.txt`. These are not real-model correctness claims.
- On a shared two-vCPU Intel Xeon VM, synthetic 8-expert, four-stream × four-tick fixture, process medians (7 measured rounds each) were B/C/C/B/B/C/C/B: **0.218 / 0.116 / 0.089 / 0.090 / 0.083 / 0.082 / 0.091 / 0.089 ms**. The early samples and overlap show substantial noise; no speedup is established. Example scratch run retained/peaked at 832 bytes with 63 reuse calls, zero evictions. Fixture and all timings are recorded under `docs/evidence/run74/`.
- The offline tuner reported the F16C alternative faster for the four sampled shapes in this VM, after the finite synthetic bitwise gate; scalar build reported it incompatible and selected the comparator. These microbenchmarks do not justify changing production dispatch, imply performance over the actual current production path, or generalize to other machines, shapes or real models.

## Remaining work

A genuinely hard bounded scratch arena with instantaneous high-water tracking and an explicit overflow/fallback policy, speculative-logit accounting, broader adversarial and model-backed correctness, and full-path target-hardware benchmarks remain open. No requested-hardware acceptance, llama.cpp comparison, 50 ms result, or GPU support is claimed.

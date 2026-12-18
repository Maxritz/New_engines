# RUN-047: greedy verification, sparse FFN and support-reuse experiments

## Decisions and status

The objective is a faster usable engine, not a fast microbenchmark with poorer or unstated output semantics. The default model execution remains unchanged; no approximate FFN, head or attention path was enabled. A greedy verifier was added as a **correctness-oriented baseline**, but its draft positions are sequential; it is not yet a fast multi-position verification kernel or full speculative-generation system. The results below do not demonstrate that the engine beats llama.cpp or reaches 10 ms. The remaining requests are explicitly listed at the end.

## Greedy multi-sequence verifier

`include/engine/speculative.h` exposes `verify_greedy_drafts`. It accepts independent sequences, each with a candidate token list and **caller-supplied target logits for its current prefix**. At each depth it batches the next matching greedy token across still-active sequences and calls the existing one-token-per-sequence decode; mismatch ends that sequence, with the target correction token returned but not committed. If all draft tokens match, the target bonus token is returned but not committed. The result contains all target logits after the accepted prefix. Ties use the lowest token ID. This is **greedy only**: no stochastic rejection sampling, tokenizer conversion, probability-distribution claim, EOS handling, streaming protocol or drafter is included. The caller must supply logits from the exact sequence prefix and coordinate scheduler, stop rules, and any sampler processors. Verifier exceptions roll back all participating sequence KV positions; external observer side effects are not reversible. Model and scheduler remain non-reentrant.

Synthetic dense-model tests exercise all-accepted, first and later mismatch, empty draft, unequal lengths, batch shrink, tie behavior, invalid token/duplicate/non-finite logits, observer failure after an accepted step, rollback and per-layer KV. Scalar and sanitizer variants passed. Tests are not proof for all models and do not test allocator failure. In a separate real Tiny-LLM benchmark, generated draft tokens were precomputed by the target, four streams × eight tokens; all accepted and final logits matched conventional batched greedy decode bit-for-bit.

**Performance is not established.** One shared-VM process, 11 paired measured rounds after warmup, alternated verifier and normal batched greedy; paired median verifier-minus-baseline was **+0.487 ms**, verifier won 5/11. Individual samples ranged 12.46–30.62 ms and 12.08–21.59 ms respectively. Draft generation was excluded, and this serial-depth verifier executes every target step; there is no theoretical verification amortization here. A proper speed candidate needs a multi-position causal target forward pass returning per-position full logits, plus a real cheaper drafter, exact stochastic sampling if desired, rollback, and end-to-end generation measurement. [Raw](evidence/run47/verifier-bench.txt).

## Offline sparse-FFN effect

`ffn_sparse_effect_probe` captures four streams ×32 synthetic teacher-forced positions at layer 0, computes full SwiGLU gate/up, chooses the 16 highest-energy contiguous 32-channel groups per token (out of 32), zeroes other channels, and re-runs the **dense** down projection offline. Its unmasked single-vector down result agrees with captured batched down within max absolute **2.98e-7**. With masking, relative RMS down-output error was **0.5102**, mean per-token cosine **0.8481**, max absolute difference **0.4625**. [Raw](evidence/run47/ffn-sparse-effect.txt).

This is neither WIDE nor trained routing: it is an oracle mask using already-computed activations and the model still performed the full gate/up/down work. It does not estimate model perplexity, generation quality or speed, and error does not establish that every other mask/trained router fails. Combined with RUN-046's ~88% union of selected groups for four independent sequences, this naive oracle mask is not suitable to ship; a trained/predictive mask and sparse weight layouts would require separate quality and end-to-end timing, including loss of batched weight reuse. Prior head-only Q8 activation probe measured changed top-1 in 3/128 cases and is not an exact substitute; this run did not implement or evaluate a sparse vocabulary head. No top-k-only API was introduced.

## Bounded-context SFI-inspired offline support probe

`bench/sfi_support_probe.cpp` captures dense FP32 query/key/value for the first query head and the sole KV head of layer 0, using Tiny-LLM's *trained 1,024-token context*. It rejects models without an explicit single KV head. The same pinned public Tiny Shakespeare window as RUN-042 supplies teacher-forced input; training overlap is unknown. For each 64-token interval ending at positions 256, 512 and 1,024, a dense refresh at 16-token intervals selects 16 highest-attention positions. Non-refresh queries attend either to sink-4 + recent-32 or to their union with this previous refresh selection. All attention calculations use stored **dense model** Q/K/V and retain the entire FP32 history. Refresh queries are excluded; there are 60 fast queries per interval. This independently tests a small support-reuse idea, **not the SFI algorithm, tokenizer-boundary trigger, packed GPU kernel, full model generation or long-context serving**. The dense hidden states are never updated with approximate attention, so later errors do not compound here. No inference timings are reported.

| End position | Method | Mean attention cosine | Mean retained dense attention mass |
|---:|---|---:|---:|
| 256 | sink + recent | 0.951744 | 0.570452 |
| 256 | plus reused top-16 | 0.961012 | 0.618911 |
| 512 | sink + recent | 0.931767 | 0.495144 |
| 512 | plus reused top-16 | 0.942084 | 0.531729 |
| 1,024 | sink + recent | 0.923890 | 0.482773 |
| 1,024 | plus reused top-16 | 0.944383 | 0.522560 |

[All RMS results](evidence/run47/sfi-probe.txt). Reused support helps this one-head diagnostic versus its simple baseline, but still omits significant dense attention mass and cannot establish language-model quality, latency, memory savings or behavior at ≥4K. Do not enable this on production model execution on this evidence. A real test needs a compatible model trained at ≥4K/16K context, full-model execution with feedback, correct per-sequence/head selection and refresh, and end-to-end quality, latency and RSS including the full backing cache.

## Flag pruning

The existing RUN-034 inventory covers model, low-level, build and CLI options, with previously removed switches and evidence-based dispositions. It is **not** a proof that all retained controls or their combinations remain valuable on the target hardware. This run did not remove any further controls: model/precision/scheduling switches cover different workloads, and deleting them without cross-workload and precision-specific evidence would discard useful functionality rather than demonstrate speed. The requested comprehensive pruning/validation therefore remains unfinished, rather than being marked complete. New verifier and probes introduce no runtime performance flags.

## Validation and environment

Shared Intel Xeon 2-vCPU VM, 2 threads, Tiny-LLM Q4_K_M SHA-256 `9db93f52244f962b30bca9ca685c9aa3d388dfa6645d15eed3144fa5aa61b4af`. Release CTest **13/13**; forced-scalar and ASan+UBSan `llama_model_test` **1/1** each, ASan leak detection disabled. [Logs](evidence/run47/). Independent unchanged-path F32 reference: **4,160,000 logits, max absolute 1.43051e-5, zero tolerance failures**, flash off and FP32 KV; [raw](evidence/run47/oracle.txt). No physical Zen 3, ≥4K trained-context fixture, allocation-failure tests, or CPU performance counters are available. Exact-model oracle covers the baseline, not hypothetical sparse variants.

## Remaining work

1. Implement **parallel multi-position** batched target verification with all candidate logits and partial commit; compare greedy and (separately) correct stochastic rejection sampling against baseline, including EOS and mixed sequence lengths. Add a real drafter and account for its latency/RSS; separately measure TTFT, TPOT, accepted tokens, end-to-end generation, and the existing fixed 4×32 all-logits benchmark.
2. Develop trained or calibrated sparse FFN/head variants and compatible quantized kernels; run all-active equivalence, full-model held-out quality and end-to-end paired latency. The single local masking test above is not that implementation.
3. Obtain suitable trained ≥4K/16K model and implement/test approximate SFI-like full-model feedback and dense-refresh lifecycle. The present one-head 1K probe is a preliminary diagnostic only.
4. Complete comprehensive flag pruning through workload/precision/CPU-specific performance and correctness matrix; preserve explicit supported behavior and update all callers/tests. Physical hardware and broader fixtures still required.
5. Continue exact head/FFN kernel and scheduling work against the requested target and pinned llama.cpp with identical output/precision semantics. Current measured goal is not met.

# RUN-033: flag audit and four-stream FFN scheduling

## Changes

Dense continuous batches of exactly four sequences, using FP32 activations and exactly two threads, now schedule gate and up projections as independent worker jobs. Their existing per-matrix kernels, outputs, observer ordering and SiLU are unchanged. This is restricted to matrices with fewer than 8192 rows, and disabled when tracing; the latter prevents concurrent writes to the non-thread-safe trace sink. MoE expert FFNs, other batch sizes, Q8 activation policies and other thread counts retain the old path. The old path also remains for traced calls, so tracing shows a different schedule and must not be interpreted as a profile of the new schedule. No public performance flag was added.

API-breaking pruning: removed model switches `set_decode_iq4_rows2` and `set_decode_f16c` and their CLI options. RUN-019 had no demonstrated 2-thread IQ4 model gain (30.305/30.425 ms) and RUN-016 had no reliable model decode F16C gain. Deleted the now-unused IQ4 two-row implementation, wrappers and associated model/kernel comparisons; low-level generic F16C conversion remains exposed and tested, as does the prefill F16C experiment. Removed the unused FP32 GEMM4 rows2 research implementation and Q4K/Q8 rows2 prototype and associated benches/tests: RUN-013 observed 56.892/128.518 ms full model and RUN-028 0.03533/0.04056 ms on a real Q4K tensor, respectively. Existing historical evidence remains in Git and prior reports. Invalid stale CLI switches are rejected rather than silently accepted.

## Timing (shared virtual Intel Xeon, two vCPUs)

Tiny-LLM Q4_K_M, 4 sequences × 32 decode ticks, context 256, FP32 engine activations and FP32 KV, every step returns all logits, model load/reset/packing excluded. Packed head explicitly enabled (6,528,000 extra bytes, ~5–6 ms setup). The before/after binaries were built from the same source and compiler except the new gate/up dispatch; both use the same opt-in head. Twelve outer pairs alternate executable order. Each `continuous_trace` invocation alternates traced and untraced runs after one warmup; below is median of its five untraced rounds, then median across outer pairs. This means traced runs run between timed untraced samples and are not an independent timing instrument.

* Before 43.290 ms; after 35.379 ms; median paired after-minus-before **−6.431 ms**, 9/12 outer pairs faster. Some host drift is evident; this is not a confidence interval or a controlled physical CPU result.
* Pinned native llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, 12 rotating-order measured rounds after 2 warmups, separate benchmark: Flash on engine 28.854 ms, llama 33.595 ms; Flash off engine 29.879 ms, llama 32.137 ms. After final pruning an additional off run was 27.870/29.009 ms. These are not before/after comparisons, and samples/host drift overlap. Flash is the reference setting only; its Flash path may cast K/V to F16 and quantized llama paths may quantize activations unlike the engine. No consistent universal win is claimed.
* **The requested 10–15 ms for the entire 128-token workload is not reached.** A packed trace before the scheduling change showed about 21–27 ms in the output head alone; measurements fluctuate and trace scopes overlap pool wait. A two-chain packed-head dot prototype was rejected after four noisy A/B pairs (no repeatable gain); a six-pair spin-on/spin-off probe likewise did not establish an end-to-end win. Do not conflate the trace-specific FFN schedule with the untraced path.

## Correctness

Independent F32 llama.cpp oracle, Tiny-LLM, two engine threads and packed head: 4,160,000 interleaved logits, max absolute 1.43051e-05, zero failures at 0.0005 + 0.0002 relative tolerance. This includes four-sequence cases using the new path. Real Tiny-MoE, unchanged MoE path: 532,480 logits max absolute 4.81606e-05, zero failures. Flash off and F32 KV; results cover the tested model/inputs only. Packed-vs-default 4×32 deterministic workload: 4,096,000 logits, max absolute 8.58307e-06, 128/128 top-1 agreement, synthetic teacher-forced mean NLL delta 4.82202e-08. Not a corpus quality claim.

CTest 12/12, scalar tensor/quant/model, ASan+UBSan model plus real packed workload (leak detection disabled), and TSan real packed workload passed. The synthetic interleaved lifecycle/KV test now uses two threads and exercises the new schedule. ASan and scalar fixtures ran in separate build directories. Raw timing samples and test outputs: `docs/evidence/run33/`.

## Remaining switch inventory and limitations

This is **not yet comprehensive pruning**. Remaining public switches are enumerated so no one mistakes the deletion for completion:

| Switch group | Decision / evidence and gap |
|---|---|
| `set_threads`, pool spin | Keep threading; bounded spin remains optional, end-to-end benefit not established in this run. Remove or retain only after CPU-use and controlled-host testing. |
| `set_fused_ffn`, `set_fused_qkv`, `set_short_prefill_parallel` | Keep pending fuller prefill workload matrix; RUN-017 showed short-8 wins, fused variants have noisy or workload-dependent results. |
| `set_prefill_f16c` | Keep temporarily: RUN-016 modest isolated/prefill benefit but mixed model results. A broader paired test or removal is still needed. |
| `set_decode_ffn_parallel`, `set_decode_ffn_tile_activation` | Keep temporarily: RUN-009 parallel gain; RUN-010 tile regressed FP32 but improved Q8 in one noisy trial. Need precision-specific repeat before deleting tile mode. |
| `set_packed_q8_head`, `set_packed_head_f16c`, `set_packed_head_four` | Keep optional: real model wins in RUN-015/018/032; memory/setup and rounding caveats remain. Packed-head subcontrols still need simplification. |
| `set_q4k_scale_cache`, integer Q8 head, IQ4 FFN/QKV and Q5 attention packing | Keep temporarily: some have kernel or model wins on TinyLlama but model effects overlap or vary (RUN-021–025); QKV in particular lacks a robust model gain and requires decision. Extra layout memory/setup applies. |
| Q8/ggml-Q8 activation and head policies | Keep explicit for precision experiments only; partial format coverage, quality differences, and no general speed win. Need an explicit product decision and full quality/performance study before removal/promotion. |
| `set_prefill_attention` | Keep strided default and tiled CPU experiment pending longer-context validation; not GPU FA2. |
| tracing, observer, `set_observe_all_prefill_tokens`, KV-copy diagnostics | Keep for validation, not throughput flags. |
| CMake `ENGINE_FORCE_SCALAR`, `ENGINE_BATCH_AUDIT`, reference path controls | Keep for correctness/diagnostics. The previously removed experimental dequant-GEMM cache option is rejected if enabled. |

Lower-level `Matrix`, quantization research APIs and benchmark-only command-line options still require their own systematic inventory and pruning. No physical Zen 3 or trained 4096-context model validation is claimed. The retained flags are not all proven useful; removing every research control or auto-enabling them without comparable tests would overstate the evidence.

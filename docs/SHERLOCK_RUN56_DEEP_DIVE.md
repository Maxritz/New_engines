# RUN-056: four-stream kernel bottleneck and follow-up

## Exact-workload performance

A focused candidate replaces software FP16-to-FP32 scale conversion inside the four-input AVX2 IQ4_NL/Q4_K matrix multiply with F16C on CPUs supporting AVX2/FMA/F16C. Weight formats and FP32 activations/KV are unchanged. The old AVX2 implementation remains for machines without F16C; scalar fallback is unchanged. The half-precision quantities are **existing quantized-weight scales**, not FP16 activations or KV. This changes CPU instructions, not a model precision setting. The Qwen performance gains below primarily involve four-way Q4_K projections; no general IQ4 improvement is claimed from this model.

Four alternating process trials in baseline/candidate/candidate/baseline order, each one warmup and four measured rounds, four streams × four ticks, two threads, all logits, 256 positions per sequence, flash off and identical quantized Qwen weights for both engines (`evidence/run56/f16c-trial.txt`):

| process | engine batched median | llama.cpp median |
|---|---:|---:|
| baseline 1 | 982.779 ms | 360.512 ms |
| candidate 1 | 607.271 ms | 379.658 ms |
| candidate 2 | 576.202 ms | 379.204 ms |
| baseline 2 | 973.862 ms | 364.188 ms |

Median of the two process medians is 978.321 → 591.737 ms (~39.5% reduction); the distribution is small and the shared 2-vCPU Xeon KVM is not target Zen 3. Llama.cpp's quantized kernels use different activation arithmetic; do not treat them as an F32 oracle. 50 ms is **not** reached and the candidate is still slower than llama.cpp. No GPU claim is made. Loading and resets are excluded. Raw per-round timings and checksums are in the evidence.

A follow-up focused wall trace (`focus.txt`) of the candidate, one warmup and four traced four-tick runs, attributes representative round 2's 596.3 ms to MoE 341.2 ms, Q/K/V 96.3 ms combined, attention output 48.0 ms, vocabulary head 96.6 ms, attention/KV 5.7 ms, norms 1.1 ms. Nested expert critical proxy is 315.9 ms, worker sum 582.8 ms, routing 2.9 ms, pool wait 73.6 ms. These are wall-time scopes including scheduling/memory/descheduling; nested scopes and worker sums overlap, so do not add them. Trace overhead and shared-host drift prohibit treating these as precise CPU-cycle attribution. The remaining highest-impact path is routed expert projection; improving request-loop overhead or attention alone cannot plausibly close the gap. Compare previous trace in RUN-054 only directionally, not as a strictly paired per-operation profile.

## Correctness

Independent ggml-dequantized F32-weight llama.cpp oracle, original Qwen engine weights, FP32 KV, flash off, two threads: 20 lifecycle steps, **19,751,680 logits, maximum absolute error 2.0504e-05, zero failures** (`f32-oracle.txt`). Four-input Q4_K/IQ4 kernel outputs also match the software-conversion eight-input kernel's first four rows exactly for tested finite random scales and shapes (`f16c_quant_test`). This does not cover every possible half NaN, exceptional floating-point environment or model. See `ctest-final.txt` and `scalar.txt` for full release and forced-scalar test results.

The distinct-quantization real-model test from RUN-055 additionally exercises depth three, two streams, separate target/draft sequence caches and replay after variable accepted prefixes, corrections and bonus tokens. 200 streams yielded 426 accepted proposals, 83 corrections and 117 bonuses, with target/draft replay logits and layer-0 KV passing. It still uses the *serial-depth* scheduler, one tiny model base quantized two ways, and is not evidence of batched multi-stream speculative acceleration. The 2,000 first-token draws and four-bin distribution check are also in `distinct-real.txt`. The production scheduler still recomputes both models for each depth; real distinct-model stochastic speedup is not established.

## Tool execution increment

`tools/chat_tools.py` supplies host-registered callable dispatch for already-parsed structured function calls. It validates all call shapes/arguments before execution, requires an explicit validation callback for each named tool, denies unregistered names, and requires host authorization immediately before each handler; it returns structured tool messages. Tests cover malformed calls, duplicate IDs, authorization, limits and results. Handlers execute in the host process and are not sandboxed; callbacks and the model-specific parser are the host application's responsibility. Authorization or execution failure after earlier calls is not atomic, and output-size validation occurs after the handler has run. Never register a general shell/network/file handler just because model output requests one. This is an incremental building block, not complete multimodal chat/tool execution. There is still no model-specific parser/generation loop, image/audio/video encoder or secure untrusted-template isolation; the Qwen test model is text-only. Those pending items require appropriate multimodal model/encoder integration and explicit deployment trust boundaries.

## Pruning and limits

This run did not remove additional public controls: existing ablations do not justify comprehensive deletion across models/hardware. RUN-054's inventory and limitations still apply; avoiding speculative removals is not equivalent to completing comprehensive pruning. The kernel has an additional hardware-specific implementation and fallback, both necessary for the measured optimization and compatibility. More expert-kernel tuning, inference scheduling, realistic multi-draft performance tests, multimodal integration and careful measured pruning remain. None should be described as complete based on this run.

# RUN-053: scheduling, chat rendering and flag pruning

## Result and limits

The requested goals are **not all solved**. A measured expert-scheduling improvement still leaves the engine slower than llama.cpp and well above 50 ms. The stochastic stream step uses cross-sequence batched decode but serial target evaluations over draft depth. Chat rendering is limited to llama.cpp's built-in text templates, not arbitrary Jinja, tools or multimodal messages. Only one experimental flag was pruned; a comprehensive flag audit remains open.

## Four-stream scheduling

`project_moe_topk` now sorts routed experts by active token count and distributes them across worker bins, avoiding potentially unbalanced contiguous expert-ID partitions. Each routed result retains its original slot and accumulation order. No activation/KV precision or default sampling policy was changed.

Alternating process order baseline/candidate/candidate/baseline, three measured rounds and one warmup per process, Qwen3 0.6B MoE, four streams × four ticks, two threads, FP32 engine activations and FP32 KV, all logits, flash off, same quantized weights: baseline engine process medians **434.064, 448.698 ms**; candidate **407.791, 379.004 ms** (median of process medians 441.381 vs 393.398 ms, about 10.9% lower). Pinned llama.cpp process medians range 346.706–372.283 ms. This is a noisy shared KVM CPU, only two candidate processes, and the reference normally uses quantized activation arithmetic. It is not physical Zen 3 or proof of a universal gain. The 50 ms target and consistent win over llama.cpp remain unmet. Raw samples: `evidence/run53/expert-balancing.txt`; a separate pre-candidate run is `four-stream.txt`.

Independent F32 llama.cpp oracle with original quantized engine weights and separately dequantized F32 reference weights, F32 KV, flash off: 20 continuous steps, **19,751,680 logits**, max absolute difference **2.0504e-05**, zero failures (`f32-oracle.txt`). This checks the candidate's numerical output under the tested sequence lifecycle, not all possible routing/workloads.

## Stochastic stream step

`speculative_stream_step` uses two distinct `LlamaModel` instances. At each depth it samples proposals from the draft distribution and applies exact rejection sampling against the target distribution, batching the emitted tokens for all active IDs in each model. It commits accepted tokens, a correction or bonus and caller-designated stop tokens; stream logits, both KV caches and PRNG state are restored on failure. Plain softmax only; vocabulary semantics and matching prefix/logit provenance are the caller's responsibility. The caller supplies prefilled sequences, capacity and stopping rules beyond token IDs.

This is an integrated synchronous *building block*, not a full request-serving scheduler: it does not asynchronously manage admission, cancellation, variable sampling policies, or draft model selection. It verifies as it samples, serially over depth, rather than parallel target verification of a completed draft. Consequently it can be slower than target-only decoding and is not a solution to speculative throughput. It has synthetic acceptance, forced rejection, stops, rollback, RNG and two-sequence KV tests; 2,000 repeated end-to-end draws per synthetic fixture check the first-token distribution with injected known distributions. It has not been benchmarked with a real separate draft model.

## Chat

`render_chat` delegates text message rendering to the linked llama.cpp built-in template implementations using the model's default or a named GGUF template. The Qwen model's rendering and error paths were tested. It does not implement all models' templates: llama.cpp's C API is not a general Jinja interpreter and the interface exposes neither tools nor multimodal content or arbitrary template variables. The rendered string is not safe to blindly tokenize with special-token parsing enabled for untrusted message content; the Qwen-specific helper still encodes content separately to isolate special tokens.

## Pruning

Removed the experimental `set_decode_ffn_tile_activation` public method, its tiled execution branch, CLI flags and dedicated benchmark. This is a **source/API breaking change** for users of that opt-in; use `set_decode_ffn_parallel` without tiled activation. The default path is unchanged. RUN-052's limited ablations and earlier RUN-010 tradeoffs motivated this scope reduction, not a universal performance conclusion: an earlier Q8 test showed a possible workload-specific gain. The remaining flags have not been comprehensively pruned. `decode-ffn-test.txt` compares remaining parallel and baseline decode for Tiny across 1–4 threads, FP32 and experimental Q8 and three prefix lengths.

## Regression

Release CTest **15/15**; ASan/UBSan synthetic model and sampling tests **2/2** (`release-tests.txt`, `asan.txt`). Real-Qwen tokenizer test is included in Release CTest with the restored model. These tests do not establish end-to-end real-model stochastic distribution or arbitrary-template support.

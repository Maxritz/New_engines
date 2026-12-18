# RUN-052: open-gap work and remaining limitations

## Summary

This run adds tested building blocks, **not a complete fix for all requested gaps**. In particular, the four-stream 50 ms objective remains unmet; there is no end-to-end stochastic speculative decoding scheduler, general chat-template implementation, or comprehensive flag-pruning proof. See RUN-051 for the existing four-stream comparison and its caveats.

## Speculation and sequence integration

`speculative_sample_decision` implements the exact rejection-sampling decision using normalized target and proposal distributions, and `verify_sampled_draft_batched` applies it to a depth-batched default-sequence target pass. It commits accepted draft tokens and returns an uncommitted correction or bonus. The caller must generate each proposal from its supplied conditional distribution, supply independent uniforms, handle EOS/stops and commit the returned token. Target probabilities are plain softmax, not a configurable temperature/top-k/penalty pipeline. There is no drafter, scheduler, sampled multi-sequence API or measured end-to-end generation-speed or distribution proof. Synthetic distribution and model-state tests are included.

The new multi-sequence greedy verifier batches over draft depth **per request**, serializing across sequence IDs. KV ownership is exchanged with the default sequence and restored. It is not a fused cross-request batch and does not establish a four-stream speedup. It and the sampled verifier are not a substitute for end-to-end integration. Batched floating-point arithmetic can affect close greedy decisions.

## Qwen text chat

The adapter now supports an optional system message and alternating user/assistant text history ending in a user turn, including the documented no-thinking generation prefix. The Qwen tokenizer tests passed against the restored model; one multi-turn no-thinking example also matched Jinja rendering of the GGUF template (`evidence/run52/chat-jinja.txt`). This is **not full chat support**: arbitrary templates, tools, multimodal inputs, other role orderings and broader template compatibility remain unsupported. User content is encoded without special-token parsing.

## Context evaluation

One sequential 4,096-token synthetic-token prefill, chunks of 128, two threads, F32 KV, flash attention off, on the shared KVM CPU: engine **572,689 ms**, pinned llama.cpp **76,616.5 ms**. Last-position 151,936 logits: max absolute difference **0.519511**, relative RMS **0.0509119**, both top-1 token 198. The llama.cpp reference uses quantized activation computation, not the F32 oracle, so these numerical differences are observational rather than an exact correctness test. Only one run, no warmup statistics or quality task; tokens are synthetic and not a coherent long document. This establishes neither long-context semantic quality nor full 40,960-token context support. Full progress and conditions: `evidence/run52/long-context-4096.txt`. The model SHA is in `model-hash.txt`.

## Performance and flag experiments

A Q6_K AVX2 high-bit shift candidate passed tensor tests but did not demonstrate a reliable gain: three alternating-process median-of-medians were 22.850 ms baseline and 23.459 ms candidate, with noisy samples (`q6-pairs.txt`). It was reverted. This does not solve the four-stream regression.

`flag_ablation` records five alternating samples per state for six one-factor scheduling switches, three short workloads, and both Tiny and Qwen models (`flag-ablation.txt`). It checks final logits between each pair; this is not exhaustive combinations, hardware, longer contexts or multi-sequence analysis. Timing noise and condition-specific tradeoffs preclude declaring switches universally useless. No public flags were removed. Prior RUN-051 inventory remains useful but comprehensive pruning is open.

## Validation

Fresh Release build and CTest: **15/15 passed** (`ctest.txt`). Real Qwen greedy verifier regression: 10 cases, 1,519,360 logits, max logit error 1.71661e-05 and max KV error 9.15527e-05 (`verifier-real.txt`). These previously existing real-model greedy tests do not prove stochastic or multi-sequence end-to-end behavior. No fresh sanitizer/scalar run or full F32 long-context oracle was completed in RUN-052. Tests and measurements run on a shared, noisy KVM host, not the requested physical Zen 3 system.

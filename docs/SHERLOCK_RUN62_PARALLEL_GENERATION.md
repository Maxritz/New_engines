# RUN-062: parallel verification in a generation step

## Implementation

`speculative_depth_step_parallel` is an opt-in complete single-default-sequence generation step. It shares the serial step's validation, transactional RNG and KV rollback, stop handling, target and draft commits, and plain-softmax policy, but uses `verify_sampled_draft_parallel`. It creates each immutable proposal snapshot by moving the distribution actually sampled, avoiding the extra full-vocabulary copy in RUN-061. It does not change the default stream scheduler.

The parallel path defers the final proposed token's draft forward until verification: if it is rejected, this forward would otherwise have been computed and immediately discarded. On full acceptance it is performed before committing the correction or bonus. This changes observer call order and counts; observer side effects cannot be rolled back. Prefix provenance, tokenizer compatibility, consistent floating-point environments, exclusive model/pool access, context capacity and stop handling are caller responsibilities. The target uses causal-prefill arithmetic, which may differ from serial target decoding. No bitwise equivalence for arbitrary inputs or exact-real sampling is claimed.

## Correctness

Synthetic fixture: 100 serial-versus-parallel steps across depths 0–4, including all-token stops, matching outputs, RNG, logits and all fixture-layer KV, plus context-failure rollback. Real Tiny-LLM Q6_K target and Q3_K_M draft (two quantizations of the same trained base): 120 paired steps, 21 non-stop rejections, 59 non-stop all-accepted cases and 40 stops; all layers' target/draft KV, returned logits, tokens, stops and RNG matched. Thirty draft forwards were avoided across all real trials (including stopped trials); a target-context failure after drafting restored both models, caller logits and RNG. Raw results: `evidence/run62/real-test.txt`. Identical serial/parallel trajectories were also checked for each full generation in the benchmark below. These finite checks are not a full distribution proof or validation across all models.

Release CTest 18/18; selected forced-scalar tests 2/2; selected ASan/UBSan tests 2/2, leak detection disabled. Logs under `evidence/run62/`. Real-model binaries are external to Git; checksums are in `model-sha.txt`.

## End-to-end generation benchmark

`parallel_generation_bench` runs 12 independent generations of 16 committed tokens per round, depth up to 3 and two threads, one warmup followed by five measured rounds. The timed region includes draft generation and sampling, proposal preparation, target prefill and verification, rewind, correction/bonus, and both models' commits. Model load, model reset, one-token prefix prefill, and pool construction are excluded. The target-only path samples and decodes 16 tokens; it uses different random consumption and token histories. The serial and parallel speculative paths start with identical seeds, verify complete token histories, final logits and RNG state, and alternate execution order. No stopping tokens are used in this timing.

On a shared 2-vCPU Intel Xeon KVM (not physical Zen 3), medians across the five round-level milliseconds/token are:

| Mode | ms/token |
|---|---:|
| Target only | 0.976 |
| Serial speculative | 2.918 |
| Parallel speculative with deferred last draft forward | 2.705 |

The candidate is lower than serial speculation in this small run, but **2.8× slower than target-only**. Model sizes are similar, so draft cost remains significant. This is not a demonstrated speculative speedup, and the overall comparison uses different target-only token paths. Per-round times, acceptance and checksums are in `generation.txt`. No claim is made about larger targets, cheaper drafters, or other hardware.

## Routed-expert follow-up

Reconstructed the previously used 416,548,640-byte Qwen3 0.6B MoE Q4_K_M from independently hash-checked Drive parts; full SHA-256 `4ad1de9e1dc20670fcc02491f4ebe84cfbde41d895d3120da79566b1e2e9afd7`. `continuous_focus` measured the original four-stream × four-tick, two-thread all-logits workload; model loading and resets excluded. Four traced elapsed samples were 594.829, 597.103, 575.178 and 587.407 ms. MoE scopes were 332–343 ms and expert critical nested scopes 309–318 ms; wall scopes include scheduling and overlap and are not additive. Raw data: `moe-focus.txt`. This confirms where to investigate on this host, but **no expert-kernel change is included**, and the 50 ms goal remains unmet. Traced timings are not a controlled baseline/candidate experiment.

The full multimodal/chat/tool loop and comprehensive pruning also remain outstanding. This run implements and tests the previously missing parallel generation integration; it does not resolve those other goals.

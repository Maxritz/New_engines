# Function flow and improvement assessment

Scope: current CPU inference and speculative-generation paths in this checkout, including the uncommitted RUN-067–069 work. Arrows describe representative calls or logical stages, not a claim that every configuration runs every stage. Line-level behavior remains defined by the source.

## 1. Normal inference: from tokens to logits

```mermaid
flowchart TD
    A[Caller supplies model path and tokens] --> B[LlamaModel constructor: load GGUF metadata and tensors]
    B --> C{Execution mode}
    C -->|Single token| D[decode: step]
    C -->|Same-sequence prompt| E[prefill or prefill_all_logits]
    E -->|One token| D
    E -->|Multiple tokens| F[prefill_batch: layer-major]
    C -->|Multiple sequences| G[MicrobatchScheduler enqueue and flush, optional]
    G --> H[decode_sequences: continuous_decode]
    C -->|Direct multi-sequence call| H
    D --> I[Embedding lookup]
    F --> I
    H --> I
    I --> J[For each transformer layer: RMS norm; Q, K, V projections]
    J --> K[RoPE; append sequence KV; causal attention]
    K --> L[Attention output projection and residual]
    L --> M[FFN norm]
    M --> N{Layer has router?}
    N -->|No| O[Dense gate and up projections; activation; down projection]
    N -->|Yes| P[project_moe: router scores and top-k selection]
    P --> Q[Group routed tokens by expert; schedule expert work]
    Q --> R[Gate and up projections; activation; down projection]
    R --> S[Weighted outputs reduced in stable slot order]
    O --> T[Add FFN residual]
    S --> T
    T --> U{More layers?}
    U -->|Yes| J
    U -->|No| V[Final norm and output-head projection]
    V --> W[Return logits; caller samples or selects token]
    W --> X{More tokens?}
    X -->|Yes| C
    X -->|No| Y[Done]
```

Implementation: `src/llama_model.cpp` (`step`, `prefill_batch`, `continuous_decode`, `project_moe_topk`); `src/microbatch.cpp`; `src/tensor.cpp` and `src/quant.cpp` for matrix dispatch/kernels. The scheduler is caller-driven, not an autonomous server: it does not wait to fill a batch. Sequence state is independent, while a model instance is non-reentrant. The output-head stage may return only the last prompt row or all rows depending on the API. Dense, specialized two-expert and general top-k paths differ internally.

## 2. Sampled parallel speculative generation

```mermaid
flowchart TD
    A[speculative_generate_parallel: target and draft logits plus state] --> B[Save positions, logits and RNG for error rollback]
    B --> C{Budget or stop reached?}
    C -->|Yes| D[Return committed tokens and counts]
    C -->|No| E[speculative_depth_step_parallel / depth_step_impl]
    E --> AA{Draft depth greater than zero?}
    AA -->|Yes| F[Draft softmax, sample token and acceptance uniform]
    AA -->|No| J
    F --> G{Need another draft token?}
    G -->|Yes| H[draft.decode and repeat]
    H --> F
    G -->|No| I[Defer last draft decode in parallel path]
    I --> J[verify_sampled_draft_parallel]
    J --> AB{Draft tokens present?}
    AB -->|Yes| K[target.prefill_all_logits for proposed tokens]
    AB -->|No| L
    K --> L[parallel_sampled_decisions: ordered acceptance rows]
    L --> M{First outcome}
    M -->|Rejection| N[Sample residual using target and actual proposal distribution]
    M -->|All accept| O[Sample bonus from target distribution]
    M -->|Required invalid row| Z[Throw; rewind target and draft; restore entry logits and RNG]
    N --> P[Rewind target and draft to accepted prefix]
    O --> P
    P --> Q{Accepted stop token?}
    Q -->|Yes| R[Commit accepted tokens and stop]
    Q -->|No| S[Decode replacement or bonus in target and draft]
    S --> T[Commit tokens, logits and RNG]
    R --> C
    T --> C
```

Code: `src/speculative.cpp`, `src/parallel_speculative.cpp`. The final deferred draft decode is performed if the whole draft is accepted, before draft rewind. In the verifier, workers may skip irrelevant suffix rows once an earlier rejection or invalid row is observed; already-running suffix work may finish. Input validation still runs upfront, and model prefill can itself reject bad logits. A rollback cannot reverse external observer side effects. The current bounded generator is single-sequence; it does not yet implement ragged cross-sequence speculative verification. This path is plain-softmax sampled generation, not a generic implementation of all sampling policies.

## 3. Improvement assessment and priority

| Priority | Area and specific next step | Why / current evidence | Risks and acceptance gate |
|---|---|---|---|
| P0 | **Reproducible complete-path benchmark.** Run the four-stream × four-tick, two-thread workload on the requested physical hardware; pair engine and pinned llama.cpp in the same session with equivalent model, tokens, cache state, outputs, thread count and timing boundaries. Record per-round distributions, cold/warm state and arithmetic differences. | The 50 ms goal is unproven; shared-VM timing is noisy and the existing llama comparison was not a same-session equivalent-arithmetic comparison. | Do not infer a win from kernel timings, nested trace scopes or different numerical contracts. Archive exact revisions, settings, output comparisons and raw samples. |
| P1 | **Routed-expert projections.** Capture realistic expert inputs, weights and occupancy; profile Q4_K gate/up and Q8 down by batch size and cache state. Develop a genuinely new exact-order kernel or packing strategy only where the profile identifies a bottleneck, then test whole-model impact. | RUN-065 fixed workload: four-token expert calls accounted for 67.4% of routed slots; traced MoE wall scope was 120–136 ms. RUN-067 one/two-token Q4 microkernels improved their measured projection times, but the whole-model samples overlapped. | Logical weight traversals are not measured DRAM traffic. Avoid re-running previously reverted candidates without a new hypothesis. Gate randomized tails/special cases, dispatch fallback, full bytewise logits and B/C/C/B workload timing. |
| P1 | **Output head and other non-expert work.** Profile head and QKV/attention on the same workload; investigate exact-compatible batching, scratch reuse, dispatch and layout using actual shapes. | RUN-065 traced head scope was 90–97 ms; even eliminating only that scope would not by itself achieve 50 ms. Tracing adds overhead and scopes can overlap. | Changes to accumulation order or activation quantization need a separate numerical contract. Measure full logits, latency and memory, not head-only timings. |
| P1 | **Speculative economics before more verifier tuning.** Find a substantially cheaper compatible draft; measure proposal forward, target prefill, acceptance/residual, commits and KV separately, then tune depth by observed acceptance and total request latency. | RUN-069 early stop improves the synthetic reject-first verifier case, but full Q6/Q3 generation stayed about 2.69–2.87 ms/token vs target-only about 0.96–1.01 ms/token. These are similar-sized quantizations of one base, not a truly cheap independent drafter. | Validate tokenizer and proposal-law compatibility and independent RNG; compare complete generation including draft construction and commits. Gate actual throughput/latency against target-only, not serial verification alone. |
| P2 | **Ragged multi-stream speculative verification.** Design an explicit sequence-ID/depth batch that shares target projection work while retaining causal masks, per-sequence KV and rollback. Compare to independent serial verification first. | Existing normal `decode_sequences` batches one token per sequence; current parallel speculative generator is single-sequence. Grouping across streams could raise useful batch occupancy, but has not been demonstrated. | Mixed lengths, stops, rejection points and failures must preserve each sequence's logits, KV, RNG and output order; bound queue delay and measure user-facing latency. |
| P2 | **Scratch and scheduling overhead.** Profile allocations and worker idle time in routing, per-expert scratch and repeated softmax; test reusable per-worker buffers or scheduling changes separately. | The general MoE path constructs routing vectors and worker-local buffers; this is a concrete potential cost, not yet quantified as the dominant bottleneck. | Reuse must not make model state reentrant or leak data across sequences; preserve deterministic reduction, exception behavior and memory bounds. Keep only measured end-to-end wins. |
| P2 | **Real chat/tool integration.** Connect a model-specific template, tokenizer, generation and structured tool-call parser to `tools/chat_loop.py`; round-trip supported models and validate malformed calls. | The existing loop delegates generation/parsing to a callback and dispatches tools; it is not a complete model-backed chat stack. | Bound input, output and turns; validate schemas and call IDs; restrict handlers externally and treat tool outputs as untrusted. Side effects cannot generally be rolled back. |
| P2 | **Multimodal integration.** Define model-specific media preprocessing, encoders, projector/embedding insertion, positional semantics and context accounting; implement one supported architecture end to end before generalizing. | Current text/tool scaffold explicitly has no media encoders. | Validate against a reference implementation on actual media, test shape/limit/error paths, and benchmark encoder plus generation rather than only text decoding. |
| P3 | **Pruning and approximate experiments.** First inventory call sites, public APIs and model formats; remove dead/redundant code only with compatibility tests. Separately test opt-in expert pruning or approximate sampling/activation paths against a frozen reference. | Existing approximate sampler is explicitly opt-in and earlier near-equal distributions exposed mismatches. Pruning may affect quality and routing. | Require held-out task quality, logit/distribution drift, edge cases, memory and complete latency; never label approximate arithmetic as exact or conflate its leaderboard with exact runs. |

## Validation plan

1. Keep the exact path and approximation experiments separately selectable and reported. For exact-behavior optimizations, compare full logits bytewise on the chosen workload, randomized kernel and fallback tests, KV state/rollback and thread-count behavior. Floating-point reordering requires a separately stated tolerance and quality contract.
2. For each performance change, compare baseline/candidate in alternating process order with warmup and raw samples; report latency distribution, throughput, memory and hardware. Include model load or queue time when the requested scenario includes it.
3. For speculative generation, compare target-only and full speculative paths with actual draft probabilities, compatible tokenizers and independently controlled randomness; record acceptance, stop behavior, draft and target costs, and errors.
4. Run Release tests, scalar reference checks and relevant sanitizers; use real-model and target-hardware checks where available. Unit or synthetic tests alone do not prove model quality, interoperability or the 50 ms objective.

Supporting measurements: `SHERLOCK_RUN65_DESIGN_REVIEW.md`, `SHERLOCK_RUN67_Q4_GEMV.md`, `SHERLOCK_RUN68_SPECULATIVE_FIX.md`, `SHERLOCK_RUN69_EARLY_STOP.md`, and `evidence/run65/`–`run69/`.

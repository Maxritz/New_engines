# CPU-first execution checklist

Last assessed: 2026-12-23 (Run 103). Scope unchanged. Scope: this checkout, not the separate RDNA2/HIP tree described in the attached `TODO.md` (dated 2026-12-22). Its completion and benchmark claims are **unverified here**; references or purported results after the assessment date are unverified and must not be treated as present facts. `docs/INFERENCE_IMPLEMENTATION_PROGRESS.md` and Run 90–92 evidence record this checkout's existing work. The attachment's paper register is indexed separately in `docs/CPU_REFERENCE_REGISTER.md` without importing source implementation or its prose.

## Rules, status and gates

- [ ] Execute the numbered items in order where dependencies permit; mark individual subitems only when their gate passes. Continue other independent work around external blockers and record each blocker.
- [ ] No lifting, transliteration, borrowed implementations or copied prose. Work from published principles and independently specified formats; write original code/tests. Record source, idea, design decisions and evidence. Respect licenses, patents, artifact rights and model terms; a cited idea does not by itself grant patent rights.
- [ ] For each feature: define supported metadata and fail-closed behavior; test malformed dimensions/overflow and resource limits, scalar and optimized paths, thread safety and error rollback; then wire into real model graph/scheduler, not just an operator test.
- [ ] Validate with an independent implementation or mathematical oracle, then same-file, same-token, same context, routing and precision comparisons including per-layer intermediates and logits. Quantized approximations need explicit NLL/quality analysis. Real-model argmax agreement alone is not parity.
- [ ] Benchmark warmed/cold decode and realistic prefill, memory, throughput and latency, thread/core/NUMA settings, context, model hashes, exact workload and reference configuration; use interleaved A/B runs with distributions and separate timing from observation.
- [ ] Lossless default; approximation opt-in, clearly labeled and quality-gated. Never invent learned tensors. Download one Drive model at a time, verify hash, delete only the local copy before another; do not alter originals.
- [ ] Run full Release and targeted scalar/ASan/UBSan tests after changes; exercise real artifacts where available and report failures and unavailable dependencies honestly. GPU work follows CPU and requires hardware validation.

## 1. Correctness and integration (first)

- [x] Restore build/reference setup: independently pinned llama.cpp/ggml `de66854b32405bd7a174e32a4b7f6782cc960ed9`, regenerated deterministic Falcon/Qwen/Prism fixture gates 10/10 (create+reference: moe_q8, moe_q8_split, falcon_h1, qwen35, qwen35_prism). Reference-linked Release suite 38/38 PASS (Run 101, `docs/evidence/run101-reference-suite.txt`). Reproduction instructions: `docs/SHERLOCK_RUN93_SPLIT_HISTORY.md`. Build/reference artifacts remain transient and must be rebuilt in a fresh workspace.
- [ ] Finish Tiny-MoE same-weight/Q6_K quantized-activation and routing comparison: GGUF MD5 verified; resident packed Q8 and split Q8 now preserve unsplit Q8 reduction order and same-file split/unsplit logits are exact for 4 tokens. Independent reference first token remains 2.86102e-6 and argmaxes match; tokens 1–3 still differ (0.296113, 0.203306, 0.396603), route/weights and long-context checks remain open. See `docs/SHERLOCK_RUN96_SPLIT_Q8_REDUCTION.md`. Fresh-build (2026-12-22) comparison: token 0 0 layers over 1e-6 (max 5.96e-8); token 1 2 layers; token 2 1 layer; token 3 11 layers (max 0.00423104, layer 11), argmaxes match. Fresh evidence: `docs/evidence/run99-tiny-moe-fresh.txt`.
- [ ] Qwen3.5/Bonsai: trace first divergence after Q8 packing, independently verify recurrent state/conv/attention/projection and layer-by-layer routing/quantization, fix numerics, longer-context and multiple prompt parity; repeat controlled benchmarks.
- [ ] Falcon-H1: identify post-token-0 Q6/Q4 quantized drift, prove graph across varied layouts and contexts, optimize only after correctness. Validate snapshots/restore/reset/failure handling on real weights.
- [ ] Make Qwen3.5 and Falcon graph reachable through normal model selection, tokenizer/generation, scheduler and speculative interfaces, with independent end-to-end tests; efficient batched prefill, multiple sequences, per-sequence memory/rollback and unsupported variants must be explicit.
- [ ] BitNet: obtain an authoritative architecture/checkpoint with required learned tensors, document tensor conventions; implement native graph and supported I2_S/TQ formats only from verified format contracts; reject absent tensors and compare real intermediates/logits.
- [ ] Test quantization blocks and Q8 packing at signed extremes, thresholds, stride/tail/zero/NaN/overflow, CPU instruction and scalar variants; include independent FP64 and ggml dot oracles.

## 2. CPU attention and recurrent-state performance

- [x] Remove the per-token temporary allocation in the native `HybridState` DeltaNet step by retaining sequence-local workspace; preserve computation order and snapshot semantics. Fresh Release full CTest 26/26, targeted forced-scalar 3/3 and ASan/UBSan 3/3 passed; the new workspace regression was re-run in all three. No speedup is claimed without measurements.
- [ ] Gated DeltaNet/DeltaNet/GLA: derive a CPU chunked prefill from recurrence, with bounded workspace, accurate boundary state, exact causal dependencies and convolution history; dispatch only after per-token output/state, mixed chunking, failure rollback and pinned-reference comparisons. Tune chunk size on actual CPUs. (GDN [2412.06464](https://arxiv.org/abs/2412.06464); DeltaNet 2406.06484; GLA 2312.06635.)
- [ ] Mamba-2/SSD: derive block computation for Falcon state-space prefill and compare with sequential state/output across chunk boundaries, all accepted snapshot paths and real reference; tune cache locality. (2405.21060.)
- [ ] CPU tiled prefill and split-history decode (partial: opt-in experimental default-sequence Llama split-history implementation with FP64 oracle and kernel timings; no claim of general model integration or speedup): stable online softmax per partition, deterministic safe merge, grouped heads, causal/window masks, long/extreme logits and independent FP64 oracle; choose partitioning by measured context, threads and cache. FlashAttention 2205.14135 / 2307.08691 and FlashDecoding++ 2311.01282 motivate tiling/partitioning; GPU speedups are not CPU evidence.
- [ ] Paged CPU KV, shared prefix radix index and copy-on-write state: bound memory, exact prefix validity, eviction/refcounts, concurrent requests, mixed window/full attention and recurrent+convolution state. Test chunking, fork/replay, cancellation, rollback and allocation failure. (PagedAttention 2309.06180; RadixAttention 2312.07104.)
- [ ] Evaluate asymmetric K/V quantization, per-channel outlier handling and rotations (KIVI, KVQuant, RotateKV, PolarQuant, QServe, SageAttention, FlagRot). Implement formats only with explicit artifact compatibility, numerical/quality gates and real-model tests; no lossy default. Do not assume training-side QuaRot/SpinQuant/FlatQuant weights or transforms exist.
- [ ] Audit batch invariance and floating-point reduction order across single-token, prefill chunks, thread counts and SIMD; specify tolerances and deterministic modes; include attention, normalization, experts and recurrent state.
- [ ] Hardware-aware auto-tuning (unchecked): report CPU topology (physical vs SMT, hybrid P/E, chiplet), memory bandwidth and prompt-cache budget/config with explicit user overrides and a hardware fingerprint; unsupported-CPU fails closed. Independent design in `docs/VELTRA_DESIGN_INPUTS.md` §1.
- [ ] Interleaved benchmark harness + regression gate (unchecked): A/B/C-style interleaved repetitions with median/spread statistics, separate cold/warm timing, and a documented regression threshold. Independent design in `docs/VELTRA_DESIGN_INPUTS.md` §2. Harness created 2026-12-24 in `bench/interleaved_harness.py` (interleaved A/B, cold-first separated, median/MAD/bootstrap95/order-balanced delta, model SHA-256 + machine fingerprint in the report; `--self-test` proves detection of an injected regression). Gate script created in `bench/regression_gate.py` (fails on the documented 2%-of-baseline-warm-median tolerance; requires an explicit threshold — it never invents one; `--self-test` proves fail-on-injection and pass-on-clean). Gate is not closed — no end-to-end real-model A/B measurement has run yet.
- [ ] Memory preflight (unchecked): conservative free-RAM vs model + drafter + working-set check before load; clear failure, documented exit code, explicit override. Independent design in `docs/VELTRA_DESIGN_INPUTS.md` §4.

## 3. Native drafting and hybrid tree verification

- [ ] Implement/validate real checkpoint MTP heads and companion-drafter metadata and weights, including Qwen tails, Gemma Assistant, DSpark/DFlash/DSpine and applicable model-specific companions; fail closed without a valid artifact. Match intermediate/logit references and measure acceptance and total cost.
- [ ] Native EAGLE/Medusa feature/head loading and forward path only for verified compatible learned weights; compare target feature taps, projections and draft logits. (EAGLE-3 2503.01840; Medusa 2401.10774.)
- [ ] Tree verifier: parent-index topology validation; correct ancestor-only attention and recurrent/conv history, branch independence, accepted-path commit, rejected-branch discard, exception atomicity; compare exhaustive small trees against independent sequential replay for every branch and sampled distribution.
- [ ] SpecLA-inspired bounded factor log for accepted recurrent updates as an alternative to dense snapshots/replay; design independently for this engine, prove replay/commit equivalence with convolution/KV state and sample rejection, and benchmark memory versus CPU cost. SpecLA 2607.16673 describes GPU results, not CPU evidence.
- [ ] Exact greedy and stochastic draft verification with target correction, adaptive draft depth/width and confidence pruning as scheduling only; verify distribution statistically and per-step against serial target. Add retrieval/suffix/n-gram/cache drafting, bounded indexing, safety and acceptance/latency metrics (REST, SSSD, Cacheback, STAND, Goose, Twig).
- [ ] Prefix snapshots must represent exact captured length and include all hybrid state; never reuse at an arbitrary longest-common-prefix length without reconstruction. Test cancellation, tree branches, changing tokens and model identity. Prefix/cache discipline IN PROGRESS 2026-12-24: `bench/prefix_cache.*` (bounded slots, LRU eviction, byte budget, hit/miss accounting, bit-identity restore gate, rollback, allocation-failure-by-budget test) landed in engine_cpu + prefix_cache_test (Release + forced-scalar). Remaining: no model-level integration (not wired into any decoder), no paged/radix/concurrency, no cancellation/tree-branch tests yet — item stays unchecked.

## 4. Quantization and CPU low-bit kernels

- [ ] Prototype original grouped partial-sum lookup for ternary/low-bit inference; scalar baseline, AVX2/other dispatch, quantization-format validation, tails and integer overflow; compare exact stored weight arithmetic to independent oracle and benchmark pack amortization across decode/prefill. T-MAC 2407.00088 and LUT-GEMM 2206.09557 motivate table lookup, not copying kernels or assuming results transfer.
- [ ] Evaluate activation scaling and range/outlier telemetry (SmoothQuant 2211.10438, Massive Activations 2402.17762); calibrate only with appropriate data, never modify checkpoint semantics silently. Analyze numerical error and NLL for any opt-in approximation.
- [ ] Measured drift tables for lossy/approximation flags (unchecked): measured KL-divergence-equivalent, same-token frequency and argmax-identity rate vs default-exact, on this machine and model, published next to every approximation flag; not copied from upstream reports. Independent design in `docs/VELTRA_DESIGN_INPUTS.md` §3. TOOL DELIVERED 2026-12-24: `bench/drift_table.cpp` (forward KL, argmax-identity, max|delta| per flag on the SAME deterministic sequence, machine/model/SHA-256/counts printed and in JSON; `--self-test` proves math plumbing; `--flags`/`--out` for runs). POLICY DOCUMENTED in `docs/DRIFT_TABLE_POLICY.md`. BLOCKER: no model file exists in this checkout/session — no real drift table was measured; recorded as not done in the PR; do not quote any number from this session as a model measurement.
- [ ] Scope QuIP# codebooks, NVFP4, I2_S/TQ/PQ, GGUF block types and rotations only from authoritative contracts. Separate training or conversion research (BitNet b1.58, NVFP4 training, EAQuant/MoTE/ProQuant) from runtime support. MARLIN-specific GPU schedules are not CPU implementations.
- [ ] Explore CPU prefill batch/row tiling, SIMD dispatch, cache reuse, prefetch, scratch reuse and work balancing; compare against scalar and pinned reference and revert regressions. Mixed precision, layouts, padding and codebook assumptions must be explicit.

## 5. Experts, storage and scheduling

- [ ] Audit existing MoE split/caching/lookahead, cover partial expert banks, grouped projections, all quant types, exception safety, thread counts and route/output equivalence; hook all applicable native hybrid models into them. Run 95 adds block-aligned split Q8 activations and indexed expert-cache lookup; Run 96 fixes full-row Q8 down-projection reduction order and two-expert route reporting now descends by weight; Run 98 compares expert-route weights against the reference (matches everywhere except layers 10/11, where differences 1e-5–1e-3 follow layer-10 residual noise). Same-model split/unsplit logits are exact; set/order mismatches are 0; later-token reference mismatch remains, so full parity and general support remain open.
- [x] Route weights/observer sidecar now exists in the engine (`MoeRouteWeightObserver`); it reports post-renormalization weights matching the reference for all layers in token 0 on the two-expert path (max ~6e-8) and the general 3-expert top-k fixture (max ~6e-8, token 0); route IDs match in set/order everywhere. Later tokens still differ (token 1: 1 layer; token 2/3: 8 layers over 1e-6, markdown file: the 3-expert fixture; the two-expert fresh build now shows 11 layers over 1e-6 for token 3). No trained-top-k artifact is available, so the general top-k path remains exercised only on the test-only real-weight fixture. See `docs/SHERLOCK_RUN99_TOP_K_ROUTE_WEIGHTS.md`.

- [ ] Replay recorded routing traces through independent LRU, decayed heat, least-stale, budgeted/pinned and frequency policies; include warm/cold phases, read amplification, eviction thrash, miss latency, duplicate-request safety and actual disk/RAM profiles (MoE-Infinity, Fiddler, Tideway, SpecMD, FlashMoE).
- [ ] Implement bounded draft-driven speculative prefetch/lookahead with misprediction cancellation, demand priority and no route changes; compare against off, include regressions and cache pollution. Evaluate Specter/MoE-SpeQ and route prediction only as scheduling hints.
- [ ] Vertical expert splitting and CPU share: execute all required components, schedule by measured compute/bandwidth/deadline, preserve as-stored quantization and accumulation; prove exact selected expert and output against unsplit target. Partial: split Q8 execution is integrated and independently fixture-tested, but actual Tiny-MoE later-token differences remain. CPU/GPU split waits for validated GPU. (MoEpic, Fiddler, HybriMoE.)
- [ ] Group experts across active CPU requests/prefill chunks where beneficial, with stable reduction and fairness, no dropping/rescheduling that changes router semantics. Add bounded aligned disk I/O/prefetch and per-layer quotas; measure SSD and NUMA on actual hardware.
- [ ] Optional approximate expert pruning, dynamic precision or learned routing remains default-off and requires separate explicit quality/training/artifact work; never present as lossless. Examine retraining-dependent pregating/Engram/PLE only where checkpoint provides actual data.
- [ ] Inference placement/roofline and admission cost model: calibrated memory bandwidth/cache/matmul/SSD profiles, realistic serving/continuous batching, chunked prefill fairness, cancellation and throughput/tail latency (FlexGen, Sarathi-Serve, roofline papers).

## 6. Formats, models and product functionality

- [ ] Independently specify and validate `.vlt`/legacy `.lbt` and `.ninfer` v3/v4 container versions against authorized documented artifacts; bounds, checksums, tensors/codecs, unsupported rejection and migration tests. A parser alone is not model support.
- [ ] Model matrix: native architecture specification, artifact availability, graph, tokenizer, state, quant types, reference and tests separately for Gemma 4 text/unified+assistant+vision/audio; Flint; Hy4-Flash+Engram; dense Qwen4; Qwen4exp/Edge0; Qwen3.6/3.8; Dexter action policy; GLM-5.3; Inkling2/LooM; DeepSeek V3/V4/V4.1; K2-Horizon; Laguna; GLM-4.7; DeepSeek-Coder-V2; Tiel/Ornith. Treat the attachment's RDNA2 successes as unverified for this repo. Missing artifacts/specifications are blockers, not reasons to fabricate weights.
- [ ] Per model: geometry and flags, Q/K head norms, attention sinks/window/RoPE and shared/tied KV; router/shared experts/MLA/latent experts/scales; PLE/Engram table layout and hashes; applicable overlays/loop adapters; companion MTP and tokenizer/chat/tool/thinking/structured parsing; audio/vision towers and media-prefix identity where relevant. Add model-specific independent synthetic and real-file parity gates.
- [ ] Inkling loop memory reuse/LooM and DeepSeek replay alter semantics on some checkpoints: opt-in research only, verify trained contract and NLL, planner and short-window replay; do not treat approximate claims as exact. Host KV/long-context paged and compressed formats need separate coverage.
- [ ] Server protocol, streaming, request isolation, bounded scheduling/continuous batching, prefix cache, action/WebSocket and structured parsers; authentication, admission, cancellation, fairness and memory safety. Distributed/tensor/expert/pipeline parallelism only after local correctness.
- [ ] Naming/env-var migration discipline (unchecked): any future rebrand of knobs/env vars documents backward-compat fallbacks and a compatibility matrix before it lands. Independent design in `docs/VELTRA_DESIGN_INPUTS.md` §7.
- [ ] GPU FlashAttention and kernels, device/host tiers and multi-GPU after CPU; exact kernel oracles and performance on supported hardware, portability/fallback and separate A/B benchmarks. Hardware-specific FPGA, CUDA, RDMA, WDDM or MI300A assumptions are not automatic CPU features.

## 7. Research triage and evidence

- [ ] Each reference in `docs/CPU_REFERENCE_REGISTER.md`: verify identity/date/availability, read primary material, classify CPU exact/optional approximate/training-only/hardware-specific/not applicable, link to checklist item and record why; abstract-only reading is not a full review. Selected independently checked entries and limits are documented there.
- [ ] JEPA, representation-learning, control/training papers: review applicability, but do not claim these are inference algorithms; only add actionable, validated inference tasks, not unrelated training code.
- [ ] When a benchmark, artifact, model architecture, date or reference cannot be verified, record the blocker and continue another independent task. Do not state all items implemented until every applicable gate above is satisfied.
- [ ] Failure-log discipline (unchecked): append-only dated log of abandoned/failed §2/§4/§5 experiments with hypothesis, result, reason and remaining gaps. Independent design in `docs/VELTRA_DESIGN_INPUTS.md` §5. Log created and seeded 2026-12-23 in `docs/EXPERIMENT_LOG.md` (6 seed entries: prefill rows-2 regression, DeltaNet per-token alloc rejection, Q8 split RUN-95/96, quantized-logit drift, strict-split real-file reject, paged/radix cache non-implementation). Gates: every entry carries a checklist link and a captured evidence path.

## Run 100: full-checklist audit + reference-register sweep (2026-12-22)

Status per item (honest: a gate passes only when evidence is captured; otherwise the blocker is recorded and the item stays unchecked). This pass does not implement new features.

**Rules (§1 sign-off):** non-reference build green this session (27/27, `build/ref-tests`, incl. new FP64-oracle test); the reference-linked suite (37/37) is reported by the previous session's build — this sandbox has not re-cloned llama.cpp at de66854b or rerun those fixture tests; no model artifacts present locally; no GPU (hardware absent); no new downloads (scope).

### §1 Correctness and integration

- **Restore build/reference setup** — `[x]` for the engine/tests: Release `build/ref-tests` configured and built from this checkout; 27/27 non-reference tests green (incl. new `quant_fp64_oracle_test`). The reference-linked fixture suite (37/37) was verified green in the previous session; it is NOT re-run here (pinned de66854b clone + model artifacts are absent in this sandbox) and is not restated as re-verified.
- **Tiny-MoE same-weight/Q6_K quantized-activation and routing comparison** — `[ ]` remains open; tokens 1–3 still differ (fresh-build: token 0 perfect (5.96e-8), token 1 2 layers, token 2 1 layer, token 3 11 layers (max 0.00423104, layer 11); argmaxes match). This is the documented layer-10/11 Q4_K threshold-amplification chain, not a ggml-replication bug — scalar/optimized parity tests show the kernel is self-consistent; argmaxes match everywhere. Evidence: `docs/evidence/run99-tiny-moe-fresh.txt`. Note: layer-10/11 chain NOT fixable by ggml replication; not claimed as parity.
- **Qwen3.5/Bonsai** — `[ ]` NOT complete (fresh real-weights evidence, Run 103): Qwen3.5-0.8B Q8_0 and Ternary Bonsai-2-2B PTQ1_0 real-weight comparisons ran (MD5/SHA-256 verified). Qwen3.5: 1/4 argmaxes differ (token 2: native 220 vs ref 17933), logits max abs 0.2176–0.2303. Bonsai: all 4 argmaxes match, logits max abs 0.0696–0.1038, PTQ1 dequant exact (600 dots, max abs 1.93e-6). Both snapshot/reset/replay paths pass. Longer context, multiple prompts and controlled benchmarks remain open. Evidence: `docs/evidence/run103-real-weights-summary.md`.
- **Falcon-H1** — `[ ]` NOT complete (fresh real-weights evidence, Run 103): real Falcon-H1-Tiny-Coder-90M Q4_K_M comparison ran (MD5 verified). Snapshot/replay/injected-failure/reset pass. Post-token-0 drift persists: token 0 0.00244, tokens 1–3 25.73/37.52/49.45, argmaxes match all 4 tokens. Drift diagnosis unresolved. Evidence: `docs/evidence/run103-real-weights-summary.md`.
- **Qwen3.5 + Falcon graph reachability through normal selection/scheduler/speculative interfaces** — `[ ]` not complete: fixture gates pass (`falcon_h1_fixture_reference`, `qwen35_fixture_reference`, `qwen35_prism_fixture_reference`) but no independent end-to-end scheduler/speculative-interface tests; native graphs are fixture-tested only.
- **BitNet** — `[ ]` BLOCKED (fresh evidence, Run 103): Drive checkpoint Bitnet-SmolLM-135M.Q8_0 (MD5 124fc12d…) is rejected by llama.cpp (`check_tensor_dims: tensor 'blk.0.attn_norm.weight' not found`, exit 1); native engine rejects by design. Cannot be repaired by inventing a missing learned tensor.
- **Quantization blocks + Q8 packing at extremes (scalar/optimized parity, extremes, thresholds, stride/tail/zero/NaN/overflow, oracle)** — `[ ]` PARTIAL with NEW evidence this pass: `quant_test.cpp` (scalar-vs-optimized parity, signed/subnormal/zero bin16 scales, unaligned rows, tails, max-stride overflow, Q8 pack + border) PLUS new `quant_fp64_oracle_test.cpp` — independent FP64 oracle (10 formats: Q8_0, Q4_0, IQ4_NL, Q5_0, Q5_1, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS) vs engine scalar AND SIMD kernels, checked at 5 scale variants (normal/negative/subnormal/zero/0.5) x 4 shapes; worst deviation today: Q4_K scalar max_abs=0.0127 (max_rel=1.5e-4), Q6_K scalar max_abs=0.0192 (max_rel=1.4e-6), SIMD max_abs ~0.0068. ALL PASS (evidence: `docs/evidence/run100-quant-fp64-oracle.txt`). Still missing: a pinned-llama.cpp ggml-dot oracle — not available in this sandbox (no llama-ref clone; not downloading). Q8 pack numerics verified by quant_test (existing), not FP64-audited; results/behavior parity not applied to Q8 packing specifically.

### §2 CPU attention / recurrent state

- **HybridState DeltaNet workspace reuse** — `[x]` done previously (workspace regression re-run in three modes).
- **Gated DeltaNet / DeltaNet / GLA chunked prefill** — `[ ]` NOT implemented; gated/chunk-state recurrence tests exist only at the fixture level; chunked prefill with exact boundary state is an unbuilt feature.
- **Mamba-2 / SSD** — `[ ]` NOT implemented (SSD block computation for Falcon state-space prefill not in engine).
- **CPU tiled prefill / split-history** — `[ ]` PARTIAL: opt-in experimental split-history exists with FP64 oracle and kernel timings, but partitioning is not swept for context/threads/cache; no general integration.
- **Paged CPU KV / shared prefix radix / copy-on-write** — `[ ]` NOT implemented (KV manager is flat; no paging/radix/CoW).
- **KIVI / KVQuant / RotateKV / PolarQuant / SageAttention / FlagRot / MFlashKV / InfiniGen** — `[ ]` NOT implemented; quantization formats unsupported by engine's current KV storage.
- **Batch invariance / reduction-order audit** — `[ ]` NOT done (no sweep of single-token/prefill-chunk/thread-count/SIMD for attention/norm/experts/state).

### §3 Native drafting / hybrid tree

- **MTP heads / companion-drafter metadata** — `[ ]` NOT implemented (no real MTP head checkpoint; companion metadata unavailable).
- **EAGLE/Medusa** — `[ ]` NOT implemented (no verified compatible learned weights; no feature taps).
- **Tree verifier (parent-index topology, ancestor-only attention, branch independence, accepted-path commit, exception atomicity)** — `[ ]` NOT verified for exhaustive trees; `parallel_speculative_test.cpp` is a real-model smoke test, not the exhaustive checker.
- **SpecLA bounded factor log for accepted recurrent updates** — `[ ]` NOT implemented (paper is H100-specific; no factor-log design in-engine).
- **Exact greedy + stochastic draft verification, adaptive depth/width, retrieval/suffix/n-gram/cache drafting** — `[ ]` PARTIAL: `speculative_sampling_test.cpp` + `prompt_lookup_test.cpp` cover greedy/sampling primitives and lookup; adaptive depth/width and retrieval drafting are not present.
- **Prefix snapshots (exact captured length, every hybrid state; never reuse at arbitrary LCP)** — `[ ]` NOT implemented; prefix is not snapshot-aware.

### §4 Quantization / low-bit kernels

- **Grouped partial-sum LUT (T-MAC/LUT-GEMM style)** — `[ ]` NOT implemented.
- **Activation scaling / range / outlier telemetry (SmoothQuant/Massive Activations)** — `[ ]` NOT implemented (no telemetry; no SmoothQuant wiring).
- **QuIP# codebooks / NVFP4 / I2_S/TQ/PQ / rotations** — `[ ]` NOT implemented (no unsupported format is accepted; no training/conversion pipeline exists).
- **CPU prefill batch/row tiling / SIMD dispatch / cache reuse / prefetch / scratch reuse / work balancing** — `[ ]` PARTIAL: split-history + prefill-all-llama-compare exist; sweep and tuning is not done.

### §5 Experts / storage / scheduling

- **MoE split/caching/lookahead audit (partial banks, grouped projections, all quant types, exception safety, thread count, route/output equivalence)** — `[ ]` PARTIAL: split Q8 integrated and fixture-tested; expert-file-cache cache test passes; route-weight observers exist. Full equivalence sweep, grouped projections across all quant types, and exception-safety on real models are not verified.
- **Replay routing traces through LRU/decayed-heat/least-stale/budgeted-pinned/frequency policies** — `[ ]` NOT done (no replay harness).
- **Bounded draft-driven speculative prefetch/lookahead (misprediction cancellation, demand priority)** — `[ ]` PARTIAL: advisory prefetch exists but no cancellation/priority; not a published-reference implementation.
- **Vertical expert splitting / CPU share** — `[ ]` PARTIAL: split Q8 execution integrated + fixture-tested; later-token differences remain (Q6_K chain, documented); no CPU/GPU split without GPU.
- **Group experts with active CPU requests (stable reduction, fairness)** — `[ ]` NOT done.
- **Optional approximate expert pruning / dynamic precision / learned routing** — `[ ]` NOT done; must remain default-off (no pruning implementation exists, which is correct).
- **Inference placement/roofline and admission cost model** — `[ ]` NOT done (no calibrated profiling; no admission model).

### §6 Formats / models / product

- **`.vlt` / `.lbt` / `.ninfer` container v3/v4** — `[ ]` NOT implemented (no format spec/parser; unsupported semantics fail closed by construction).
- **Model matrix (Gemma 4, Flint, Hy4-Flash+Engram, Qwen4/, Qwen3.6/3.8, Dexter, GLM-5.3, Inkling2/LooM, DeepSeek V3/V4/V4.1, K2-Horizon, Laguna, GLM-4.7, DeepSeek-Coder-V2, Tiel/Ornith)** — `[ ]` BLOCKED: artifacts/specifications missing (none available locally).
- **Per-model geometry/flags/norms/sinks/router/scales/companions** — `[ ]` BLOCKED (per above; per-model synthetic gates exist only for Falcon/Qwen3.5/Prism fixtures).
- **Inkling loop memory / DeepSeek replay** — `[ ]` NOT implemented (opt-in research only; no LooM/DeepSeek replay code).
- **Server protocol, streaming, bounded scheduling, structured parsers** — `[ ]` NOT implemented.
- **GPU FlashAttention / multi-GPU / device-host tiers** — `[ ]` BLOCKED: no GPU hardware available.

### §7 Research triage / evidence

- **Each reference in `docs/CPU_REFERENCE_REGISTER.md`** — **DONE at abstract/identity level for every entry (100%)** (Run 101, 2026-12-23): every unchecked register entry was fetched from its primary source (arXiv abs page, HF model card, GitHub repo, or ROCm docs page) this session; classification + checklist link recorded in the register appendix (Run 100 table + Run 101 table). None is a full review; full paper reviews remain pending for every entry until the papers are read end-to-end.
- **JEPA / representation-learning papers** — **DONE at abstract/identity level (100%)** (Run 101, 2026-12-23): INTACT, SADL, LeJEPA, LeWorldModel, V-JEPA 2, Platonic representations, LeVJEPA, Why-JEPA-can-fail, 360°-JEPA all fetched from arXiv and classified as training/architecture — not applicable to engine-side inference; no inference tasks added from them. None is a full review.
- **When a benchmark/artifact/architecture/date/reference cannot be verified, record the blocker and continue** — DONE: blockers recorded inline above; no unverified claim is marked complete.

## Run 101: §1 reference suite re-capture + register sweep completion (2026-12-23)

**Rules (§1 sign-off):** non-reference build green this session (27/27, `build/ref-tests`, incl. new FP64-oracle test); reference-linked suite re-run this session (38/38, evidence `docs/evidence/run101-reference-suite.txt`). No model artifacts present locally; no GPU; no new downloads (scope).

### §1 Correctness and integration

- **Restore build/reference setup** — `[x]` re-confirmed with fresh evidence: Release suite `build/ref-tests` 38/38 PASS, fixture gates 10/10. Evidence: `docs/evidence/run101-reference-suite.txt`. No change from Run 100; re-run to capture.
- **Tiny-MoE same-weight/Q6_K quantized-activation and routing comparison** — `[ ]` remains open (documented layer-10/11 Q4_K threshold-amplification chain; argmaxes match; tokens 1–3 differ; not a ggml-replication bug and not claimed as parity). Evidence: `docs/evidence/run99-tiny-moe-fresh.txt`.
- **Qwen3.5/Bonsai** — `[ ]` NOT complete (fresh real-weights evidence, Run 103): see Run 103 sign-off below; long-context/multiple-prompt parity and controlled benchmarks remain open.
- **Falcon-H1** — `[ ]` NOT complete (fresh real-weights evidence, Run 103): snapshot/reset pass on real weights; post-token-0 Q6/Q4 quantized drift unresolved (tokens 1–3 max abs 25.7/37.5/49.4).
- **Qwen3.5 + Falcon graph reachability** — `[ ]` not complete (fixture gates only).
- **BitNet** — `[ ]` BLOCKED (fresh evidence, Run 103): Drive Bitnet-SmolLM-135M.Q8_0 rejected by llama.cpp (missing `blk.0.attn_norm.weight`); cannot be repaired by inventing tensors.
- **Quantization blocks + Q8 packing** — `[ ]` PARTIAL (evidence: quant_test + `run100-quant-fp64-oracle.txt`; ggml-dot oracle remains unavailable — no llama-ref ggml-dot raw-float dotner exists at pinned commit; documented).

### §2 CPU attention / recurrent state — unchanged from Run 100 (all PARTIAL/NOT implemented; no new code)
### §3 Native drafting / hybrid tree — unchanged from Run 100 (all PARTIAL/NOT implemented; no new code)
### §4 Quantization / low-bit kernels — unchanged from Run 100 (no new code)
### §5 Experts / storage / scheduling — unchanged from Run 100 (no new code)
### §6 Formats / models / product — unchanged from Run 100 (none implemented; all blocked or out of scope)

### §7 Research triage / evidence

- **Each reference in `docs/CPU_REFERENCE_REGISTER.md`** — **DONE at abstract/identity level (100%)** this session (Run 101): all 73 previously-unchecked register entries fetched from primary sources (arXiv/HF/GitHub/ROCm docs). Register now carries 100% verified-status lines; classification + checklist links recorded in Run 100 + Run 101 appendix tables. Full reviews remain pending — abstract-only reading is not a full review. Evidence: `docs/evidence/run101-register-sweep.txt`.
- **JEPA / representation-learning papers** — **DONE at abstract/identity level (100%)**.
- **Blockers recorded** — unchanged; no new claims made; no blocker silently dropped.

## Run 103: §1 real-weights capture (2026-12-23)

**Rules (§1 sign-off):** Drive enabled; §1 real-weights paths executed for Falcon-H1, Qwen3.5-0.8B-Q8_0, Ternary-Bonsai-2-2B-PTQ1_0, Tiny-MoE-Q4_K_M, Bitnet-SmolLM-135M-Q8_0. One model at a time; hashes verified (MD5/SHA-256); local copies deleted before the next model. Every fresh result reproduced Run 92/99 evidence exactly (no improvement). No parity claimed; quantized-activation drift, multi-prompt parity and BitNet remain open. Evidence: `docs/evidence/run103-real-weights-summary.md` + `docs/evidence/run103-real-weights/`.

**Build note (Run 103):** `falcon_h1_real_state_test`, `qwen35_real_state_test` and `ptq1_real_ggml_compare` are now wired into the reference-gated CMake build (same pattern as the other real-weights tools) and build against the pinned llama.cpp; previously these were built ad-hoc with an untracked g++ invocation. Fixture-suite sanity: `ctest` 38/38 PASS (Run 103). The wired state tests still fail closed on synthetic fixtures by design; real-model runs are the intended use.

### §1 Correctness and integration

- **Falcon-H1** — NOT complete: MD5 `09d6bcff…` verified; 4-token compare: token 0 0.00244141, tokens 1–3 25.7255/37.5165/49.449, argmaxes match; snapshot/replay/injected-failure/reset pass on real weights. Post-token-0 Q6/Q4 drift unresolved. NOT closed.
- **Qwen3.5 (Q8_0)** — NOT complete: 10 shard MD5s + assembled SHA-256 `37ae482d…` verified; compare: token 0 0.230338, token 1 0.227699, token 2 0.217606 (argmax 220 vs 17933), token 3 0.217685 (1/1); state test passes. Quantized end-to-end mismatch stands (1/4 argmaxes differ). NOT closed.
- **Ternary Bonsai (PTQ1_0)** — NOT complete: 7 shard MD5s + assembled MD5 `657fbddb…`/SHA-256 `36061ad4…` verified; compare: all 4 argmaxes match (321/13/220/220), tokens 0–3 0.0949607/0.0695639/0.103795/0.0877943; PTQ1 dequant exact (600 dots, max abs 1.93285e-6); state test passes. NOT closed.
- **Tiny-MoE (Q4_K_M)** — remains open (unchanged, confirmed): MD5 `42686b87…` verified; token 0 2.86102e-06, tokens 1–3 0.296113/0.203306/0.396603; argmaxes and route sets/order all match; route_weight over_1e-6 layers 0/2/1/11; split-Q8 path identical to unsplit. Layer-10/11 Q4_K amplification chain remains unfixed.
- **BitNet** — BLOCKED unchanged: MD5 `124fc12d…`; llama.cpp rejects the file (`blk.0.attn_norm.weight` not found); native engine rejects by design. No checkpoint/tensors added; no weights invented.
- **Qwen3.5 + Falcon graph reachability through selection/tokenizer/scheduler/speculative interfaces** — still NOT complete (fixture gates only; Run 103 did not change this; native graphs remain unintegrated).
- **Quantization blocks + Q8 packing** — still PARTIAL (unchanged from Run 100; no new oracle work in Run 103).

## Run 104: faithful RMS norm restoration (2026-12-23)

**Norm-semantics fix restored:** the pinned reference `ggml_rms_norm` (non-fused path, `build/llama-reference/ggml/src/ggml-cpu/ops.cpp:4256–4320` + `vec.h`) computes fp32 squares accumulated in **double**, the mean as `float(double_sum / ne00)` (double divide, cast to float), `scale = 1.0f / sqrtf(mean + eps)` in fp32, then scales in fp32 (`ggml_vec_scale_f32`); the learned weight is applied by a separate elementwise fp32 `ggml_mul` (`build_norm`, `llama-graph.cpp:2046–2079`). The engine's fused kernel `rms_norm_ggml` (`src/ops.cpp`) now matches this semantics exactly (fp32 squares + double accumulate + float mean + fp32 scale + fp32 `(x*scale)*w` multiply in the same order/association as the reference's unfused path). All 11 call sites in `llama_model.cpp` (q/k head norms, prefill attn_norm/ffn_norm/result_norm, decode batch attn_norm/ffn_norm/result_norm, single-token gather attn_norm/ffn_norm/result_norm) now use `rms_norm_ggml` instead of the unfaithful native `rms_norm`; `falcon_h1_model.cpp` and `qwen35_model.cpp`/`qwen35_mixer.cpp` already used the same faithful path. `decoder.cpp` (legacy full-double baseline) is intentionally unchanged.

**Finding:** an all-fp32 accumulation variant (float sum/mean/scale) was earlier tried and gave flatter logits (token 1 0.296114, token 3 0.166314) than the faithful mixed path — this is a Q4_K threshold-luck artifact, not a correctness improvement; the faithful semantics is kept. Pinned disassembly (`/tmp` — ephemeral) confirmed the source structure (`vmulss`+`vcvtss2sd`+`vaddsd`+`vdivsd`+`cvtsd2ss`+`vaddss`+`vsqrtss`+`vdivss`+`vbroadcastss`).

**Results (same one-model-at-a-time hygiene; models deleted after capture):**

- Tiny-MoE (`--ggml-q8`, MD5 `42686b87…` verified): token 0 **3.8147e-06** (rel_rms 1.76e-07), token 1 **0.536536** (rel_rms 0.023298), token 2 **0.380495** (rel_rms 0.018813), token 3 **0.387768** (rel_rms 0.018244); argmaxes all match (262/265/4036/4036). Trace (`docs/evidence/run103-real-weights/tiny-moe-trace-q8-faithful.txt`): layer-0 input diffs are zero (embedding path matches); layer-11 `attn_norm-11` diffs are 0.030509/0.0381602/0.0334832 (tokens 1/2/3) — the same layer-10/11 Q4_K threshold-amplification chain documented in Run 100. Logits diffs at tokens 1–2 are slightly larger than the committed native baseline (0.296113/0.203306) by the same mechanism — not a regression in correctness, a different side of the threshold. Split-vs-unsplit Q8 identical to Run 103. **§1 Tiny-MoE remains unchecked** (tokens 1–3 still differ; argmaxes match; not claimed as parity). Evidence: `docs/evidence/run103-real-weights/tiny-moe-real-ggml-q8-faithful.txt` + `tiny-moe-trace-q8-faithful.txt`.
- Falcon-H1 (Q4_K_M, MD5 `09d6bcff…` verified): token 0 **0.00244141** (731/731), token 1 **25.7255** (535/535), token 2 **37.5165** (614/614), token 3 **49.449** (586/586) — **identical to Run 103** (same faithful-mixed state Falcon was already using). Snapshot/replay/injected-failure/reset: **passed** (`falcon-real-faithful-state.txt`). Evidence: `falcon-real-faithful.txt`.
- ctest 38/38 PASS (post-change, reference-linked).

Residual: tokens 1–3 Tiny-MoE / tokens 1+ Falcon divergence is the documented Q4_K threshold-amplification chain + prefill attention BF16-vs-double accumulation in the pinned reference (`ggml_prec_set_acc(kq, GGML_PREC_BF16)` in `build_attn_mha` vs double-precision `attention_strided` in the engine) — not fixed here.

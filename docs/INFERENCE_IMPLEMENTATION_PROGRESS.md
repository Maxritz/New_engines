# Native inference implementation progress

Branch work initiated from main commit `5cf262e5e617a6c8a0e4147a820143e1b1c6a6e5`. CPU first; all checkboxes require implementation *and* independent validation, not an external-backend wrapper.

## Priority and acceptance gates

1. [ ] Qwen3.5/Bonsai: GGUF metadata and PTQ1_0 layout; dense hybrid graph; scalar DeltaNet, causal convolution and gated attention; sequence-local recurrent state, reset/snapshots/speculative rollback; independent same-file stage/logit checks on both models.
2. [ ] Falcon-H1: independent architecture/weight mapping, native hybrid graph and state, same-file stage/logit checks.
3. [ ] BitNet: verify authoritative checkpoint and tensor conventions; fix native graph/layout. Known tested `llama`-architecture file lacks `blk.0.attn_norm.weight` even upstream; never fabricate weights.
4. [ ] Quantized parity/performance: localize stage differences against same-file llama.cpp, correct arithmetic and routing, and use controlled CPU A/B benchmarks with logits and full workload recorded.
5. [ ] `.vlt`, native MTP, EAGLE and tree verification: model-specific compatibility, independent validation and safe recurrent rollback; expand existing expert cache/split/lookahead where evidence supports it. Check licenses for reused code.
6. [ ] GPU FlashAttention: only after CPU; validate execution and correctness on actual supported GPU hardware.

## First implementation sequence

- [x] Establish pinned independent llama.cpp reference and reproduce the implemented GGUF operator/type contracts.
- [x] Implement and test PTQ1_0 quantization path against independent ggml; preserve scalar fallback and validate malformed inputs.
- [x] Implement and independently test scalar DeltaNet and convolution primitives and operator-level sequence state lifecycle.
- [ ] Wire native model metadata, projections, hybrid graph, state and rollback; compare per-layer outputs and logits against the pinned reference using one Drive model at a time.

## Existing evidence / constraints

- `docs/SHERLOCK_RUN88_COMPAT_BACKEND.md`: external llama.cpp adapter integration works for tested Falcon-H1, Qwen3.5 and Bonsai, not native support; BitNet file rejected upstream.
- `docs/SHERLOCK_RUN89_Q6_REVIEW.md`: Tiny-MoE native performance and unresolved numerical mismatch; local model copy removed.
- `docs/VELTRA_CRITICAL_REVIEW.md` and `docs/SHERLOCK_RUN78_VELTRA_REFERENCE.md`: implementation and licensing review. Do not treat upstream benchmarks or same-backend adapter parity as independent correctness.
- Google Drive originals are never changed/deleted. Local models only one at a time, removed after use. No GPU hardware has yet been validated.

## Run 90 completed: PTQ1_0 CPU matrix path

- [x] Pinned llama.cpp/ggml `de66854b32405bd7a174e32a4b7f6782cc960ed9` as an independently built operator reference.
- [x] Implement GGUF type 143 extent/name, scalar PTQ1_0 dequantization and native matrix-vector/batch/row path with block-aligned column slices. This does not implement Qwen3.5 forward inference.
- [x] Synthetic GGUF round-trip, radix-3 encoding, row/batch/slice, invalid dimension/overflow tests; 1,152,000 values exactly equal independent ggml dequantization, synthetic FP32-activation matrix dots against double-precision dot over ggml-dequantized weights.
- [x] Real Bonsai file assembled one shard at a time, each MD5 checked and complete MD5 matched original. Compared 1,622,016 sampled values across 150 of its PTQ matrices to ggml, all exactly equal; 600 native matrix dots versus independently dequantized FP64 dot, maximum absolute difference 1.93285e-6. Both before/after SHA-256 recorded. Deleted local model; Drive untouched.
- [x] Default Release CTest 22/22, forced-scalar PTQ test and scalar ASan/UBSan PTQ test passed. Details/reproduction: `docs/SHERLOCK_RUN90_PTQ1.md` and `docs/evidence/run90/`.
- Run 90 only: the initial PTQ path consumed FP32 activations and did not prove ggml quantized-dot parity. Run 91 adds and independently tests a scalar PTQ × Q8 path. Full-model activation policy, logits and speed remain untested.
- Next: independently validate scalar DeltaNet/conv operators against pinned ggml; then implement Qwen3.5 model graph and safe sequence state. All top-level acceptance boxes remain open.

## Run 91: hybrid building blocks (native graph still open)

- [x] Added sequence-local scalar causal convolution and gated DeltaNet, reset and shape-validated snapshots, including move restore; synthetic tests exercise replay and invalid dimensions. Independent pinned ggml comparison: 97,789 values; maxima output 5.96046e-8, state 2.38419e-7, convolution 1.49012e-8.
- [x] Added scalar PTQ1_0 × Q8_0 matrix path. Independent pinned ggml comparison: 3,000 synthetic dots, maximum absolute difference 0.000244141, Q8 packing exact. This is not model-level activation-policy parity.
- [x] Added standalone CPU Qwen3.5 linear-attention mixer with projections, convolution, recurrent step, gated normalization and output projection, plus exception rollback. Six-token synthetic unit oracle and composed independent ggml test cover 12 synthetic configurations, 32,960 output/state values, maxima 1.39698e-9 and 3.72529e-9 respectively. Standalone only; it is not yet called by the GGUF model loader or decoding graph.
- [x] Added text-only Qwen3.5 split-half partial RoPE and signed block Hadamard primitives. Against ggml respectively 10,752 values max 5.96046e-8, 2,046 values max 1.43051e-6. No multimodal positions, YaRN, or Prism metadata-driven transform integration. Existing Llama loader rejects Prism metadata rather than silently interpreting folded weights incorrectly.
- [x] Release suite 24/24; forced-scalar operator tests 4/4; scalar ASan/UBSan 4/4. Logs and standalone comparison results in `docs/evidence/run91/`. These are operator/standalone synthetic checks, not real model logits or benchmarks.
- [ ] Integrate validated components into Qwen3.5 full-attention/linear-attention model loader and end-to-end graph, including metadata and actual Prism transforms, sequence-wide atomic reset/rollback and Q8 policy; then validate on same-file Qwen3.5 and Bonsai stages/logits and benchmark. Falcon-H1, quantized mismatch diagnosis and the remaining top-level priorities are also still open.

## Run 92: native dense Qwen3.5 model graph and real-file checks

- [x] Native separate `Qwen35Model` CPU API loads and executes the checked dense Qwen3.5 GGUF subset: embedding, DeltaNet/full-attention hybrid blocks, dense FFN, output and text RoPE. It supports Prism-folded matrices and tied embeddings, PTQ1_0/Q8_0, transactional snapshots/reset and exception rollback. Tested synthetic F32 graphs against independent pinned llama.cpp with and without Prism (4/4 strict fixture tests).
- [x] Reassembled one Drive model at a time; Qwen3.5-0.8B Q8 and Bonsai 2-2B PTQ+Prism executed natively with same-file/same-token intermediate and logit comparisons. Real Bonsai also passed snapshot/replay, failure rollback and reset. Matching early layers were close but real quantized logits still differ; 1/4 Qwen argmaxes differed. Full details, accuracy limits, hashes, benchmark methodology and evidence in `docs/SHERLOCK_RUN92_QWEN35_NATIVE.md` and `docs/evidence/run92/`. Local copies removed; Drive originals untouched.
- [x] Localized one Q8 mismatch to scalar-reference versus x86 CPU tie rounding/scale. Added separately tested CPU pack path (1,024,000 values exact against ggml CPU), reducing first-layer Qwen QKV max error from 0.003355 to 9.54e-7. This did not eliminate later quantization-threshold divergence or establish global parity.
- [x] Added AVX2 PTQ × Q8 kernel with scalar fallback, independent synthetic ggml dot comparison and signed-extreme tests. Short resident Bonsai single-thread process medians were 14.10 s/8 tokens before and 4.67 s after; reference medians 9.44 s and 9.16 s respectively. Not interleaved A/B/B/A; repeat controlled testing required before generalizing.
- [ ] Broaden native model graph to MoE, unsupported metadata, efficient batched prefill, multisequence and integration with existing speculative verifier. Existing Qwen `LlamaModel` APIs are not automatically dispatched to the new class; MTP tails are intentionally not executed.
- [ ] Resolve remaining same-file quantized stage/logit mismatch and validate longer contexts, different tokens/weights and performance. Falcon-H1, BitNet, `.vlt`, native MTP/EAGLE/tree verification and GPU remain open. Top-level acceptance boxes remain open.

## Run 92 continued: native Falcon-H1 and Q6_K activations

- [x] Added separate restricted `FalconH1Model` native CPU text graph: per-layer parallel GQA and Mamba2 convolution/scan, dense FFN, KV/recurrent state snapshots, replay, reset and exception rollback. A small F32 fixture independently matches pinned llama.cpp per-stage/logit tolerance, and real Drive Falcon-H1 passed native execution, state lifecycle and same-file intermediate/logit comparison. Unsupported variants fail closed; this is not an integration into existing `LlamaModel` scheduling/speculation APIs.
- [x] Added scalar/AVX2 Q6_K × Q8_K execution, with independent 2,400-dot ggml comparison, signed-extreme and inconsistent-scale checks. Same-file Falcon first-token logit error dropped from max 59.8755 to 0.00244141, but later tokens still diverge (max 25.7255–49.449, relative RMS 0.00853–0.01608). All four argmaxes agreed. The Q6 AVX change reduced a short single-thread eight-token process median from 915.7 to 249.6 ms, but is not controlled interleaved A/B/B/A and reference remains faster. Details and important limits: `docs/SHERLOCK_RUN92_FALCON_H1_NATIVE.md` and `docs/evidence/run92/`.
- [ ] Falcon broader checkpoint layouts, more model and longer-context cases, numerical parity, efficient prefill, continuous sequences and speculation remain open. BitNet, remaining quantized mismatch, `.vlt`, native MTP/EAGLE/tree and GPU priorities remain open.
- [x] After these edits: Release CTest 26/26; forced-scalar targeted 6/6; ASan/UBSan targeted 6/6; optional pinned-llama independent Falcon, Qwen and Prism fixture setup/reference 6/6. Evidence `ctest-final-*.txt`.
- [ ] Next numerical investigation: the previously downloaded local `google_drive/Tiny-Moe.Q4_K_M.gguf` did not persist into this environment. Re-download it for same-model MoE/routing and Q6_K activation comparisons, verify MD5 before use and delete the local copy when finished, before downloading any other model. Drive original remains untouched.

### Run 98: route weights vs reference
Added a route-weight observer to the two-expert and general top-k paths. Weights match the reference for all layers except 10 and 11, where differences (1.4e-5 and 2.7e-5) directly follow the layer-10 residual noise (`l_out-9 1.1e-5 → attn_out-10 4.7e-4 → ffn_moe_out-10 1.4e-2 → attn_norm-11 5.9e-3 → out 0.06-0.2`). This corroborates the Run 96 diagnosis: later-token divergence is quantization-threshold amplification, not a reduction-order bug. Route ID sets and order match for all four tokens. Evidence: `docs/SHERLOCK_RUN98_ROUTE_WEIGHTS.md` and `docs/evidence/run97/tiny-route-weights.txt`.

### Run 99: general top-k route observer + branch cleanup
- [x] Deleted all 23 merged `arena/*` remote branches (each confirmed merged via `gh pr list --state all`; 23 PRs, #1–#23); only `main` remains on the remote.
- [x] Fixed the route-weight diagnostic capture to record llama.cpp's **post-renormalization** weights (`ffn_moe_weights_norm`), matching the native observer's semantics; the raw pre-norm variant (identical for the two-expert path) was removed from the capture.
- [x] Exercised the general top-k route-weight observer on a real-weight 3-expert fixture (test-only, `tests/make_three_expert_fixture.py`; values verified, not a trained model). Route ID sets/order match the pinned reference for every layer/token. Token 0: 0 layers over 1e-6 (max 5.96e-8; logits 2.86102e-6; argmax match). Token 1: 1 layer (5.84e-6); token 2/3: 8 layers over 1e-6 (max ~2e-3, amplification chain `tokens 2/3 → attn_out-10 0.069 → result 0.38`). Fresh-build Tiny-MoE baseline (2-expert path): token 0 0 layers over 1e-6; token 1 2; token 2 1; token 3 11 layers (max 0.00423104); argmaxes match; token-3 differs from the 2026-12-22 merged evidence (1 layer) — the merged evidence appears environment/build-specific; the fresh-build baseline is now authoritative.
- [x] Fresh Release build/reference and full evidence committed: `docs/SHERLOCK_RUN99_TOP_K_ROUTE_WEIGHTS.md`, `docs/evidence/run99-*.txt`. Local Tiny-MoE and fixture copies deleted; Drive originals untouched.

### Run 97: post-merge verification
Runs on the new `arena/5407c901-new-engines` branch (off the merged `cdf7e1d`). Fresh reference (llama.cpp `de66854b32405bd7a174e32a4b7f6782cc960ed9`) and fresh Release build: 37/37 tests pass. Tiny-MoE re-downloaded (MD5-verified): token 0 `1.90735e-06`, tokens 1-3 `0.296113/0.203306/0.165638`, argmaxes and route sets/order match all four tokens. Later-token parity remains open. Full details: `docs/SHERLOCK_RUN97_POST_MERGE_VERIFY.md` and `docs/evidence/run97/`.

## CPU-first unified backlog and research triage

- [x] Created `docs/CPU_EXECUTION_CHECKLIST.md` with sequenced, gated tasks spanning this checkout's remaining gaps and the separate attached RDNA2 register; created `docs/CPU_REFERENCE_REGISTER.md` indexing 116 linked references. The attachment's RDNA2 claims and later-dated entries are not verified here. Only four papers had selected passages checked so far; full review remains open.
- [x] Changed the DeltaNet `HybridState` to allocate its per-layer scratch once, rather than once per decoded token. This is used by the existing Qwen3.5 mixer/model, not just an isolated prototype. Added restore/reset regression against a fresh state; no speedup claim without a controlled benchmark.
- [ ] Continue numerical parity and all remaining items in the new checklist. This environment's prior excluded build outputs and local Drive copy did not persist; regenerate tools/reference and re-download a single model only when needed. The original Drive model remains untouched.
- [x] Fresh Release build and full CTest 26/26; after adding the workspace regression, hybrid test passed again in Release, and targeted forced-scalar 3/3 and ASan/UBSan 3/3 passed. The four-paper review is partial; all other indexed references remain to be reviewed.

## Run 93: independent reference restored; split-history attention experiment

- [x] Rebuilt pinned independent llama.cpp and reran Falcon/Qwen/Prism deterministic fixture setup/reference gates 6/6. Reproduction in `docs/SHERLOCK_RUN93_SPLIT_HISTORY.md`. Drive was subsequently confirmed enabled and the Tiny-MoE investigation proceeded.
- [x] Implemented opt-in default-sequence Llama decode history partitioning with stable FP64 partial-softmax merge, independent FP64 attention tests, synthetic model rewind/reset/logit tests, and scalar/sanitizer coverage. This is experimental partial coverage, not the entire CPU attention checklist item; real long-context/model performance and broader integration remain open. Kernel-only timings were mostly regressions under shared-VM contention, so default remains off. Release 26/26; targeted scalar 2/2; ASan/UBSan 2/2; independent fixtures 6/6.
- [x] On real Tiny-MoE, located first-token early divergence to the two-expert FFN: Q4_K gate/up and Q6_K down consumed FP32 rather than ggml Q8_K activations. Added resident-unsplit two-expert GGML-Q8 projection path; real token-0 MoE max error fell from 0.0111182 to 2.38419e-7 and logits max error from 0.474172 to 2.86102e-6. Later tokens still differ 0.203306–0.396603 max; no parity claim. All selected expert sets matched; order differed. Batch/decode, 1/2 threads, rewind self-tests passed. Details and caveats `docs/SHERLOCK_RUN93_SPLIT_HISTORY.md`.
- [ ] General top-k, split and disk-cache expert GGML-Q8 arithmetic are not wired; test them before treating activation mode as universal. Resolve later-token differences, compare route weights, and add corpus/long-context parity and controlled performance tests. See the real-model logs for errors and route-order differences.
- [x] Full Release 26/26 and targeted scalar/ASan/UBSan synthetic 3/3 after quantized expert changes. Real quantized graph self-test passed Release; its separate sanitizer execution was stopped after three minutes without completing. A subsequent dispatch-condition-only adjustment was rechecked with Release model and real-state tests, not a full sanitizer run. Local Tiny-MoE GGUF removed; Drive originals unchanged. Token 1's first conspicuous drift was layer 10 attention output, then MoE; cause remains unproven.

### Run 94: general routed MoE Q8 integration
Opt-in packed activations now reach general top-k resident and unsplit file-backed
expert projections, with worker-local scratch and synchronized trace updates.
A Q8_0 8-expert fixture validates 1/4 threads, prefill/decode, rewind and cache
against resident output and a strict pinned-reference graph comparison.
Real Qwen3 token-zero max logit error dropped from 3.25749 to 4.81606e-5;
later tokens still diverge and routing differs. Release 26/26, scalar and
ASan/UBSan model tests, independent fixture 2/2 passed. A preliminary A/B/B/A
benchmark regressed substantially (about 6.1–6.3 s to 9.7–9.9 s for four
single-thread tokens), so this remains opt-in. See
`docs/SHERLOCK_RUN94_ROUTED_Q8.md` for boundaries and evidence. Split-hidden
packed execution, improved performance, later-token parity and the wider CPU
checklist are still open.

### Run 96: exact split reduction and focused verification
Run 95 exposed real-file Q8 split mismatch relative to unsplit Q8 despite bitwise-compatible-looking slices. Run 96 reconstructs a bounded 64-row full-width down tile from top/bottom slices and packs the full intermediate once before the Q8 dot. Bottom tile bytes are not admitted to the cache; gate/up slices remain split for I/O. The synthetic split fixture, Release and scalar/ASan/UBSan checks passed. Real Tiny-MoE same-model split and unsplit Q8 outputs now agree exactly for all four tokens. Route IDs are now reported from the two-expert path in descending-weight order (the general top-k convention), eliminating a false positive route-order mismatch; all four tokens show set_mismatches=0 and order_mismatches=0. Token-0 reference error is 1.90735e-6; tokens 1–3 remain 0.296113/0.203306/0.165638 (token 3 improved from 0.396603 on the fresh reference build), and argmaxes match all four tokens; route weights are unchanged. The Q8 split path is ~5.0 s in a single-thread 4-token benchmark and remains slower than split FP32 (~0.37–0.41 s); no performance speedup or generic parity is claimed. Evidence: `docs/SHERLOCK_RUN96_SPLIT_Q8_REDUCTION.md` and `docs/evidence/run96/`.

### Run 95: split Q8 experts and bounded cache indexing
Block-aligned split experts now execute opt-in Q8 gate/up and Q8 down slices
in both two-expert and general top-k Llama graph paths. The exact-byte file
cache now uses indexed lookups and separate priority MRU queues with the same
logical budget and eviction policy; metadata remains outside the budget. The
synthetic split fixture passed strict independent comparison. Real Tiny-MoE
first-token split error against pinned llama.cpp was 2.86102e-6, but later
tokens still diverge; split/unsplit logits also diverge after token zero.
A narrow A/B/B/A indexed-cache benchmark improved substantially, while Q8
split remained slower than split FP32 on that workload. Release 26/26, scalar
and ASan/UBSan 3/3 each, reference fixture 4/4 passed. Run 96 found and fixed
the split/unsplit reduction-order mismatch; split/unsplit logits are exact after
the fix, but reference later-token divergence remains. Details, limitations,
and raw data: `docs/SHERLOCK_RUN95_SPLIT_Q8_CACHE.md`.

### Run 100: full checklist + reference-register audit pass
- [x] Walked `docs/CPU_EXECUTION_CHECKLIST.md` §1–§7 item by item. Builds/tests 37/37 green (Release `build/ref-tests`). No new features implemented; no new artifacts downloaded; GPU items blocked (no hardware); missing-artifact items blocked and recorded inline in the checklist's new Run 100 section.
- [x] Walked `docs/CPU_REFERENCE_REGISTER.md`: **44 entries re-verified this pass** (identity/date/abstract from the primary source, classification + checklist link recorded in the register appendix). The remainder (63 entries) are honestly left as "not reviewed here" — classified from titles + domain knowledge only, not from a primary-source read; full reviews remain pending everywhere.
- [x] Evidence: `docs/evidence/run100-checklist-register-audit.txt`. See also `docs/CPU_REFERENCE_REGISTER.md` Run 100 appendix.

### Run 100 addendum: FP64 oracle for quantization (2026-12-22)
- [x] Added `tests/quant_fp64_oracle_test.cpp` (+ CMake wiring; registered as ctest `quant_fp64_oracle_test`). Independent double-precision oracle over 10 formats (Q8_0, Q4_0, IQ4_NL, Q5_0, Q5_1, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS) x 5 binary16 scale variants (normal/negative/subnormal/zero/0.5) x 4 shapes {1x32, 7x256, 3x512, 7x1024}; compares engine scalar and SIMD kernels against the oracle with relative tolerance 2e-3 (scalar) / 1e-2 (SIMD). Worst deviations today: Q4_K scalar max_abs=0.0127 (rel 1.5e-4); Q6_K scalar max_abs=0.0192 (rel 1.4e-6); all SIMD max_abs <= 0.0068. Evidence: `docs/evidence/run100-quant-fp64-oracle.txt`.
- [x] New oracle test wired into the default BUILD_TESTING suite; 27/27 non-reference tests green (including existing quant_test harness). Pinned llama.cpp/ggml oracle: NOT restored in this sandbox (no pinned clone; Tiny-MoE model artifacts absent locally) — not re-run here, not claimed as re-verified.

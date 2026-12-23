# Run 105: real-weights close-out — §1 checklist (2026-12-23)

Scope: §1 of `docs/CPU_EXECUTION_CHECKLIST.md` — Tiny-MoE, Qwen3.5-0.8B, Bonsai-2-2B PTQ1_0, Falcon-H1, graph reachability, BitNet (blocked), quantization-block/Q8-packing probes. Method: pinned reference `de66854b32405bd7a174e32a4b7f6782cc960ed9` freshly rebuilt this session (`build/reference-build/bin/libllama.so`, Release), native engine from this checkout, each Drive artifact downloaded one at a time, MD5-verified (or SHA-suffix check for shards), executed, then deleted locally. Drive originals were never modified. No model was downloaded more than once per file.

Faithful path = q8 activation packing ON (default). `--fp32` is a diagnostic only and is never lossless-evidence. Harness-provided argmax/logits comparisons are report-only (no invented thresholds); strict gates are kept as-is and recorded as failing where they fail.

## File inventory (all deleted after verification)

| Model | Size | Source | MD5 |
|---|---|---|---|
| Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf | 58,597,984 B | single file | `09d6bcff0df8470fac880b6d7a822087` ✓ |
| Qwen3.5-0.8B-Q8_0.gguf | 833,592,096 B | 10 × 83,886,080 B (last 78,617,376 B) | shard MD5s verified, assembled |
| Ternary-Bonsai-2-2B-PTQ1_0.gguf | 429,183,456 B | 7 × 62,914,560 B (last 51,696,096 B) | shard MD5s verified, assembled |
| Tiny-Moe.Q4_K_M.gguf | 90,008,224 B | single file | `42686b875636d57e93d1b4d5c11ddcbe` ✓ |
| Bitnet-SmolLM-135M.Q8_0.gguf | 71,983,392 B | single file | `124fc12da0f6f6896a78876930a0da72` ✓ |

Local copies (all seven) were deleted after use. Drive originals untouched.

## Per-model results (Run 105)

### Tiny-MoE (`moe_real_llama_compare`, Q4_K_M)

| Path | argmax match | logits max abs (tok 0/1/2/3) |
|---|---|---|
| Faithful (`--ggml-q8`) | 4/4 (262/265/4036/4036) | **3.8147e-06 / 0.536536 / 0.380495 / 0.387768** |
| Default (FP32 diagnostic) | 4/4 | 0.403437 / 0.930955 / 0.831987 / 0.821181 |
| Split (`--split-q8`) | 4/4 | identical to faithful (3.8147e-06 / 0.536536 / 0.380495 / 0.387768) — split/unsplit exact |
| Strict split (`--strict-split-q8`) | FAILS at native construction (exit 1) | — |

- Route set/order mismatches: 0 everywhere (faithful, split, default). Route weights over 1e-6: token 0 → 0, token 1 → 9, token 2 → 9, token 3 → 9 (trace: `tiny-moe-real-trace.txt`).
- `--trace-q8` (threshold-amplification analysis): token 0 → 0 layers over 1e-6; tokens 1–3 → 9 layers each, same logits as faithful.
- **Strict-split gate: FAILING on real file.** Native rejects `--strict-split-q8` (32-column block, hidden width 2048): `expert split must be within hidden width and quantization aligned` (`src/llama_model.cpp:250`). Synthetic-fixture `moe_q8_split_fixture_reference` (ctest) still passes; real-file strict-split is unresolved. Recorded, not fixed. Evidence: `tiny-moe-split.txt`, `tiny-moe-split-default.txt`.
- Multi-prompt (3 × 72 tokens, ctx 80, q8 ON): **8/216 argmax mismatches** (prompt 0 → 2, prompt 1 → 3, prompt 2 → 3), overall max abs **0.584579** (prompt 1). Tokens 1–3 pattern persists. Evidence: `tiny-moe-multi.txt`.
- Bench (2 × 20 tokens, ctx 24, 5 rounds): **1/40 argmax mismatches**, overall max abs **0.465726** (prompt 1). Native ~19.3 s vs ref ~0.30 s. Evidence: `tiny-moe-bench.txt`.
- Default FP32-activation path is strictly worse (token 3: 0.821181 vs faithful 0.387768) — confirms the faithful `--ggml-q8` path is the right comparison; `--fp32` is a diagnostic that does NOT match the reference.

### Qwen3.5-0.8B-Q8_0 (`qwen35_real_llama_compare`, faithful / `--fp32` diagnostic)

| Path | argmax match | logits max abs (tok 0/1/2/3) |
|---|---|---|
| Faithful (q8 ON) | 3/4 (token 2: **native 220 vs ref 17933 — DIFFER**) | **0.230338 / 0.227699 / 0.217606 / 0.217685** |
| `--fp32` diagnostic | 3/4 (token 2 same) | 0.472907 / 0.261852 / 0.246072 / 0.246948 |

- State test (`qwen35_real_state_test`): prefill/snapshot/replay/injected-failure/reset **PASSED** (`qwen-real-state.txt`).
- Multi-prompt (3 × 32 tokens, ctx 48, q8 ON): **2/96 argmax mismatches** (prompt 1 position 11 native 372/ref 198; prompt 2 position 3 native 2820/ref 3782), overall max abs **0.346049**. Evidence: `qwen-multi.txt`.
- Bench (2 × 20 tokens, ctx 24, 5 rounds): **1/40 argmax mismatch** (prompt 1 position 11, native 372/ref 198), overall max abs **0.346049**. Native ~57.8–58.1 s vs ref ~2.3 s. Evidence: `qwen-bench.txt`.
- Tokens 1–3 drift persists (0.21–0.23 faithful); `--fp32` is NOT better (token 0: 0.4729 vs 0.2303) — q8 packing is not the cause. 1/4 argmaxes differ (token 2) — unchanged since Run 92/103; documented, not fixed.

### Bonsai-2-2B PTQ1_0 (`qwen35_real_llama_compare`, faithful / `--fp32` diagnostic)

| Path | argmax match | logits max abs (tok 0/1/2/3) |
|---|---|---|
| Faithful (q8 ON) | 4/4 (321/13/220/220) | **0.0949607 / 0.0695639 / 0.103795 / 0.0877943** |
| `--fp32` diagnostic | 4/4 | 0.0668336 / 0.0526016 / 0.0677029 / 0.0632806 |

- State test (`qwen35_real_state_test`): **PASSED** (`bonsai-real-state.txt`).
- Multi-prompt (3 × 32 tokens, ctx 48, q8 ON): **2/96 argmax mismatches** (prompt 0 position 10 (native 26/ref 198); prompt 2 position 19 (native 46/ref 1226)), overall max abs **0.178524**. Evidence: `bonsai-multi.txt`.
- Bench (2 × 20 tokens, ctx 24, 5 rounds): **1/40 argmax mismatches** (prompt 0), overall max abs **0.178524**. Native ~47.3–47.7 s vs ref ~18.9 s. Evidence: `bonsai-bench.txt`.
- The `--fp32` diagnostic is *better* than faithful on every token (max 0.0668 vs 0.0949) — again, q8 packing is not the drift cause; recorded for honesty, not as lossless-evidence.

### Falcon-H1-Tiny-Coder-90M.Q4_K_M (`falcon_h1_real_llama_compare`, `falcon_h1_real_state_test`, `multi_prompt_real_llama_compare`)

Committed faithful/fp32 captures from Run 104 retained (`falcon-real-stages.txt`, `falcon-real-fp32.txt`). Fresh Run 105 captures:

- State test (`falcon_h1_real_state_test`, fresh file): **PASSED** (`falcon-real-state.txt`).
- Multi-prompt (3 × 32 tokens, ctx 48, q8 ON): **9/96 argmax mismatches** (prompt 0 → 6: positions 2, 10, 13, 14, 29, 30 — position 0 matches at 0.003; prompt 1 → 1: position 23; prompt 2 → 2: positions 1, 3), overall max abs **214.86** (prompt 0 position 24, rel_rms 0.307) — the drift is large; `rel_rms` at matching positions is 0.008–0.057. Evidence: `falcon-multi.txt`.
- Bench (2 × 20 tokens, ctx 24, 5 rounds): **4/40 argmax mismatches** (prompt 0: positions 2, 10, 13, 14; prompt 1 → 0), overall max abs **86.7145** (prompt 0 position 19, rel_rms 0.0806076, argmax match). Native ~10.8–12.2 s vs ref ~0.18–0.22 s. Evidence: `falcon-bench.txt`.
- Post-token-0 faithful drift (0.00244 / 25.7255 / 37.5165 / 49.449) persists; the fp32 diagnostic is **worse** at token 0 (130.525) and only slightly better at tokens 1–3 (30.7567 / 44.5342 / 42.0071) — q8 packing is not the cause; attention path / BF16-vs-FP64 accumulate is the documented source.

### BitNet (blocked — NOT closed)

- `Bitnet-SmolLM-135M.Q8_0.gguf` (MD5 `124fc12da0f6f6896a78876930a0da72`, 71,983,392 B) — reference loader and native loader both reject the same file at **load** time.
- Reference: `check_tensor_dims: tensor 'blk.0.attn_norm.weight' not found` (`qwen35_real_llama_compare`, exit 1).
- Native: `missing tensor: blk.0.attn_norm.weight` (native `LlamaModel` probe, `/tmp/bitnet_probe`).
- Evidence: `bitnet-rejection.txt`. BitNet remains **BLOCKED — missing `blk.0.attn_norm.weight`; no closure possible without an authoritative checkpoint**. Unchecked; never closed by this run.

## Graph reachability (documented explicit gap — NOT claimed reachable)

Verified by grepping the wiring path in this checkout:
- `Qwen35Model` (`include/engine/qwen35_model.h`) and `FalconH1Model` (`include/engine/falcon_h1_model.h`) are **standalone classes** — no tokenizer, scheduler, model-selection, or speculative-interface wiring. Constructed directly by callers (tests, harnesses) — there is no central model-selection factory for hybrids.
- The speculative/scheduler interfaces (`verify_greedy_drafts`, `verify_greedy_draft_batched`, `verify_greedy_drafts_batched_depth`, tree verification, `SpeculativeStep`, `ParallelGeneration`) (`include/engine/speculative.h`, `include/engine/parallel_speculative.h`) all accept `LlamaModel&` only (`#include "engine/llama_model.h"`). No `Qwen35Model`/`FalconH1Model` overload exists.
- `SpmTokenizer`/`LlamaCppTokenizer` are independent of model selection (`include/engine/tokenizer.h`, `include/engine/llama_cpp_tokenizer.h`).
- `decoder.cpp` (legacy full-double baseline) is unrelated to hybrid models.
- No hybrid model is reachable through normal model selection, tokenizer/generation, scheduler, or speculative interfaces. The native graphs are fixture/mile-stone-gated only. **Gap recorded; no `[x]` claimed.**

## Checklist disposition (§1 rows)

All §1 rows are recorded **open**; no `[x]` flips this pass (see rules: no `[x]` without a passing gate and captured evidence):

- Tiny-MoE: Open. Routes match, faithful/split logits match. Tokens 1–3 differ (0.5365/0.3805/0.3878 faithful; argmaxes match); multi-prompt drift (8/216) and strict-split gate both fail.
- Qwen3.5/Bonsai: Open. State tests pass on real weights; single-token and bench show 1/4 argmax diffs (Qwen3.5) and 2/96 multi-prompt mismatches (Qwen3.5, Bonsai) — not parity; numerics not fixed; longer-context parity not run.
- Falcon-H1: Open. State test passes on real weights; post-token-0 drift unresolved (25.7/37.5/49.4 faithful; fp32 diagnostic worse); multi-prompt 9/96 and bench 4/40 mismatches recorded.
- Graph reachability (Qwen3.5/Falcon end-to-end): Open — explicit gap, no `[x]`.
- BitNet: Open — BLOCKED (missing tensor); rejection confirmed.
- Quantization-block/Q8-packing extremes: Open — Run 100/103 FP64-oracle evidence stands (scalar/optimized parity, signed/subnormal/zero/tails, Q8 pack verified); a pinned-llama.cpp ggml-dot oracle remains absent. Run 105 does not add an FP64 oracle.
- Restore build/reference setup: already `[x]` (Run 101); sub-gates for fixture suites remain unchanged.

## What remains for closure

1. Tiny-MoE tokens 1–3 numeric gap (documented layer-10/11 Q4_K threshold-amplification chain); un-split-vs-strict-split real-file parity; long-context multi-prompt parity.
2. Qwen3.5/Bonsai numeric stabilization; token-2 argmax mismatch (Qwen3.5) — root cause unresolved; longer-context parity.
3. Falcon-H1 post-token-0 drift; graph proof across varied layouts/contexts; argmax-bearing bench across longer context.
4. Graph reachability wiring + independent end-to-end interface tests (scheduler/speculative/tokenizer) for Qwen3.5 and Falcon.
5. BitNet: authoritative checkpoint with `blk.0.attn_norm.weight` (or another authoritative source) — required before any closure.
6. Extremes/Q8-packing probes: pinned-llama.cpp ggml-dot oracle (pending availability).

## Local copies

All local copies were deleted after verification (see `google_drive/` — empty). Drive originals were never modified. Reference build is left in place at `build/reference-build` (transient, not committed); `build/ref-tests` binaries left in place.

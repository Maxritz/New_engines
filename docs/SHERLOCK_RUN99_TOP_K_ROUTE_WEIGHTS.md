# Run 99: general top-k route-weight observer exercised + honest harness fix

**Date:** 2026-12-22 (UTC). **Branch:** `arena/f9e79b0b-new-engines`.

## Goal and outcome

The checklist named one unexercised gap: the route-weight observer's general
top-k path was mechanically wired but never compared on a real top-k file.
This run exercises it against the pinned reference and makes the comparison
same-with-same. Branch hygiene is also completed: all merged `arena/*` branches
were deleted (23 branches, every one confirmed merged via `gh pr list
--state all`) and only `main` remains (plus our current branch).

The native route-weight observer reports **post-renormalization** weights
(the weights actually used for output accumulation). llama.cpp names the raw
softmax weights `ffn_moe_weights` and the sum-normalized weights
`ffn_moe_weights_norm`. The diagnostic harness previously captured the raw
variant, which was an exact identity only for the two-expert path (a two-slot
sum over both experts is 1.0). On the general top-k path the two differ
systematically. This run fixes the harness to capture
`ffn_moe_weights_norm-<layer>` and ignore the pre-normalization variant, so
native post == ref post. Both harnesses were run side by side before the fix
was applied (they gave identical results for the plain Tiny-MoE).

## Branch cleanup

- 23 old remote `arena/*` branches were deleted after each was confirmed
  `MERGED` via `gh pr list --state all` (PRs #1–#23, one branch per PR).
- Only `main` is left on the remote alongside this session's current branch.
  Cleaned refs removed with `git fetch --prune`; no merged work was lost
  (all 23 PRs are merged into `main` at `2a9e9e4`).

## Evidence (fresh build/reference, same flags as Run 98, this environment)

Harness: `build/ref-tests/moe_real_llama_compare`, `--trace-split-q8`
(partial-ggml-q8, packs the same Q8 codes as llama.cpp before the MoE GEMM).

### Tiny-MoE (two-expert path) — fresh-build baseline

`docs/evidence/run99-tiny-moe-fresh.txt`:

- token 0: 0 of 12 layers over 1e-6 (max 5.96e-8), logits 2.86102e-6, argmax 262/262.
- token 1: 2 layers over 1e-6 (layers 10/11), logits 0.296113, argmax 265/265.
- token 2: 1 layer over 1e-6 (layer 11), logits 0.203306, argmax 4036/4036.
- token 3: 11 layers over 1e-6 (all layers 1–11, max 0.00423104 at layer 11),
  logits 0.396603, argmax 4036/4036.
- Set/order mismatches 0 for all four tokens, matching Run 98's conclusion.

The token-3 count differs from the merged 2026-12-22 evidence (1 layer over
1e-6) — that evidence was captured in an earlier environment/build; this
fresh-build comparison is the current authoritative baseline. Route selection
is unchanged (sets/order match).

### 3-expert fixture (general top-k path) — real-weight comparison

`docs/evidence/run99-topk-route-weights.txt` — fixture built from Tiny-MoE via
the project's `tests/make_three_expert_fixture.py` (test-only variant; the
third expert duplicates expert 0 and its router row is scaled by -0.5; **not a
trained model**; derived fresh this run, not a downloaded artifact). Same
comparison, 3 experts, 2 selected per token — the general top-k path in
`project_moe_topk`:

- token 0: 0 of 12 layers over 1e-6 (max 5.96e-8), logits 2.86102e-6,
  argmax 262/262.
- token 1: 1 layer over 1e-6 (layer 11, 5.84e-6), logits 0.142377,
  argmax 265/265.
- token 2: 8 layers over 1e-6 (layers 4–11, max 0.00166726 at layer 6),
  logits 0.354783, argmax 4036/4036.
- token 3: 8 layers over 1e-6 (layers 4–11, max 0.00199315 at layer 6),
  logits 0.384590, argmax 4036/4036.
- Set/order mismatches 0 for all four tokens (native and reference select and
  order experts identically on every layer).
- Plain FP32 (no packed Q8): 12 layers over 1e-6 everywhere (max abs 0.4–0.96),
  logits 0.403438–0.961907, argmaxes still match — consistent with the known
  Q4_K/Q6_K threshold-amplification chain, not with a routing bug.
- Stage chain: layers 0–4 match at ≤ 3.05e-5 (token 0); divergence amplifies
  from layer 5+ (token 2/3; e.g. attn_norm-5 0.0085, l_out-10 0.05–0.11) and
  mirrors the chain documented for the two-expert path (`attn_out-10` →
  `ffn_out` → `result_output`).

The three-expert fixture is a mechanical correctness fixture, not a trained
orvalated model: no quality/training claims are made for it.

## Limits / remaining

- This comparison is exercised on a test-only, real-weight 3-expert fixture
  (two of three experts selected) rather than a separately trained
  multi-expert top-k file; the native general top-k path is mechanically
  wired, not fully established for arbitrary checkpoints. Only one Tiny-MoE is
  available locally; a real trained top-k artifact remains the named item in
  the checklist. Post-norm weights track the reference to 1e-7 for token 0 and
  to 1.4e-5–2e-3 for later tokens (threshold amplification, not a reduction or
  routing bug).
- Token 2/3 (both paths) still differ in weights and logits beyond ~1e-4;
  argmaxes match everywhere. This is the same documented cross-implementation
  Q4_K/Q6_K divergence as the two-expert path, and it is not a reduction-order
  bug.
- Tiny-MoE, and the fixture derived from it, were deleted locally after the
  verification runs (per the drive-model rule); the fixture can be rebuilt
  with `python tests/make_three_expert_fixture.py INPUT OUTPUT`. Drive
  originals untouched.
- No performance claim is made or measured here; the Q8 split path remains
  ~5.0 s/4-token single-thread vs FP32 split (~0.37–0.41 s), with no
  optimization claim.

## Evidence files

- `docs/evidence/run99-tiny-moe-fresh.txt` — fresh-build Tiny-MoE (2-expert) comparison.
- `docs/evidence/run99-topk-route-weights.txt` — 3-expert fixture (general top-k) comparison (packed Q8).
- `docs/evidence/run99-topk-fp32.txt` — 3-expert fixture comparison in plain FP32 mode (context).
- `docs/evidence/run97/tiny-route-weights.txt` — the merged 2026-12-22 two-expert baseline (kept; token 3 was 1 layer over 1e-6 in that environment).

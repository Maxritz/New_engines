# Run 106 — RoPE-by-stream-position spec + windowed sink attention for llama

**Date:** 2026-12-17 (local UTC). **Branch:** arena/868b988e-new-engines.
**Model:** google_drive/tinyllama-15M-stories-Q3_K_M.gguf
(sha256 58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003).

## What was delivered

1. **RoPE-by-stream-position spec** (`docs/SINK_WINDOW_ROPE_SPEC.md`) — layout,
   rotation rules and fixture definitions for sliding-window + sink attention.
   Keys and queries are always rotated by absolute stream position — never by
   ring-slot index. The fixture (`tests/sink_window_rope_fixture.cpp`) simulates
   the spec's contract for positions 0..1999 (default sinks=4, window=256).
2. **Windowed sink attention, llama-only** (opt-in): `attention_windowed`
   (per-token, decode + sequence paths) and `attention_windowed_causal`
   (tiled prefill, K blocks skipped below the rolling-window floor). Pinned
   sinks [0, sinks) + rolling window [max(sinks, total-window), total).
   `PrefillAttention::WindowedSink` + `set_windowed_sink_attention(window, sinks)`.
   With window >= total the attended set is the full causal set — this is the
   parity-exact default for the opt-in path.
3. **V-pruning (decode-time only, approximation)** — rolling-window tokens
   whose score is more than `margin` below the running max are dropped before
   softmax; sinks are never pruned. Changed denominator — not lossless parity.
   `set_v_prune_margin(margin)`.
4. **Model parity gate** (`tests/sink_window_model_test.cpp`):
   - phase1: window>=context — bit-identical logits (max_abs=0, 1,248,000 values)
   - phase2: window=32 (window<context) — documented approximation, delta 1.207
   - phase3: V-pruning margin=1.0 — documented approximation (delta 0.1555)
   - phase3b: sequence paths (prefill + batched decode) — match exact
   - phase4: argument validation (out-of-range sinks/window, NaN margin)
   - fixture: `sink_window_rope_fixture` — positions 0..1999, sinks=4, window=256
5. **V-pruning margin measurement** (`bench/v_prune_margin_bench.cpp`) — see
   `v_prune_margin_bench.txt`. Prefill must be exact (0.0 delta).

## Measured numbers (not parity claims)

- phase1 (window >= context=256, sinks=4): values=1,248,000, max_abs=0.
- phase2 (window=32<context): max logit delta = 1.20712 (documented approximation).
- phase3 (window=256, margin=1.0): decode logit delta = 0.155505 (documented approximation).
- v_prune_margin_bench (prefill=16, decode=4, window>=context):
  - margin 0.25 | KL 0.736574 | argmax-identity 0.8 | max|delta| 8.1466 | prefill delta 0.0
  - margin 0.50 | KL 0.466584 | argmax-identity 0.8 | max|delta| 6.2081 | prefill delta 0.0
  - margin 1.00 | KL 0.252078 | argmax-identity 0.8 | max|delta| 5.4881 | prefill delta 0.0
  - margin 2.00 | KL 0.081810 | argmax-identity 0.8 | max|delta| 2.2384 | prefill delta 0.0

## Interpretation (honest)

- Windowed sink attention with window >= context is **bit-identical** to the
  exact default path — the opt-in pipeline is exact-by-default, as designed.
- V-pruning is NOT a free win: max|delta| 5.5–8.1 and KL 0.25–0.74 at margins
  0.25–1.0. At margin 2.0 the drift shrinks (KL 0.08, delta 2.24) but argmax
  identity is still 4/5 — one position's argmax flips at every margin.
- The drift is therefore NOT driven by the window; it is driven by the pruned
  softmax denominator. Sinks are never pruned (load-bearing). Prefill is
  never pruned (0.0 delta above).
- drift_table is NOT run here: it hardcodes a 4 GiB working set which exceeds
  the sandbox available memory (fails closed). The measurement above uses the
  dedicated bench with an explicit 256 MiB working-set instead; do not copy
  either measurement into any claim that requires 4 GiB.

## Qwen35

Unchanged. The llama path is the only one wired; qwen35's sequential-decode
prefill is not part of this change (no windowed mode there either). The
memory preflight blocker on the real Qwen3.5 model is unchanged and is
recorded separately — do not present Qwen35 numbers as current.

## What is NOT covered / not evidenced here

- No claim that V-pruning is lossless; it is labeled approximation everywhere.
- No claim that window < context is lossless. It is documented approximation.
- KL/argmax-identity identity is NOT logit equality.
- No run on the real Qwen3.5 file; the merge succeeded but the run is blocked
  by memory preflight (recorded earlier; not bypassed).

Evidence files in this directory: `sink_window_model_test.txt`,
`v_prune_margin_bench.txt`.

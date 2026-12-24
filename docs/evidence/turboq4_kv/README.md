# TurboQ4 engine KV quantization — evidence and status

**Date:** 2026-12-17 (UTC).
**Branch:** arena/617fe847-new-engines
**Model target:** google_drive/Qwen3-0.6B-MoE-A0.5B-Q4_K_M.gguf (qwen3moe)

## What this added

Engine support for **turboq4 (planar-inspired 4-bit) KV quantization**, as an
opt-in; not an engine default. The default remains exact FP32.

- `include/engine/ops.h` — `enum class KVPrecision { FP32 = 0, TurboQ4 = 1 }`;
  `KVCache` gains an optional precision constructor argument, `precision()`,
  `set_precision()`, `storage_bytes()`, and the TurboQ4 dequantize API
  (`dequantize_head_range()` for a per-head slice of any position range into
  caller scratch, `dequantize_value_head_range()` for the value slice,
  `dequantize_full()` for the whole live view, `head_dim()`/`kv_heads()`).
  Default construction stays exact FP32. In TurboQ4 mode the cache retains
  only the packed state — `keys()`/`values()` return `nullptr` and the
  full FP32 view is dequantized per call, never retained.
- `src/ops.cpp` — planar-inspired 4-bit quantization (NOT the upstream kernel).
  Per KV-head slice (width = kv_heads × head_dim), K and V are stored as a
  FP32 L2 norm + nibble-packed 4-bit indices over a deterministic seeded 2D
  block rotation (`mt19937(42)`, same angles for every position of a width)
  with Gaussian Lloyd-Max 16-level centroids; the full pipeline mirrors
  `bench/kv_planar_probe.cpp`'s independent implementation (same seed, same
  codebook order): the rotation, the Lloyd-Max iteration, the inverse
  rotation. Storage layout (packed): norms at `[position * kv_heads + head]`,
  packs at `[(position * kv_heads + head) * pack_head + byte]` where
  `pack_head = (head_dim + 1) / 2`.
- Attention — the strided/windowed kernels now have packed-read variants
  (`attention_strided_packed()`, `attention_windowed_packed()`) reading the
  packed cache per chunk (scores pass + weighted-V pass, identical two-pass
  arithmetic to the FP32 kernels), used by the decode/sequence paths. The
  batched prefill paths (strided, windowed-causal, tiled-causal) dequantize
  one KV-head slice per call into scratch (per-head scratch, flat layout of
  `(start + n) * head_dim` floats) and read the FP32 kernels from that scratch;
  the packed cache is the only persistent state.
- `src/llama_model.cpp`, `include/engine/llama_model.h` — `LlamaModel` gains
  `set_kv_precision(KVPrecision)` and `kv_precision()` + `kv_storage_bytes()`.
  Opt-in: `set_kv_precision(TurboQ4)` requires every default/sequence cache to
  be empty (throws `std::logic_error` otherwise); new sequences inherit.
  CLI/engine default is unchanged.

## Measured / verified (this session, synthetic fixture, synthetic test)

Synthetic MoE fixture (see `tests/llama_model_test.cpp`), context 8, 3 tokens
prefilled (width 4, heads 2, hidden 8, 4 experts, 2 blocks, vocab 8):

- storage: exact FP32 = 96 logical KV bytes; turboq4 = 60 logical KV bytes
  (ratio 0.625) — the packed state is ~7.9x smaller on the MoE geometry
  (per layer: FP32 at 1024 positions = 8.39 MB → turboq4 = 1.06 MB).
- logits drift (exact vs turboq4, 3-token prefill): max abs delta 0.00403053
  — **approximation, NOT parity**.
- determinism: two fresh engine instances produce bit-identical logits in
  turboq4 mode (seed + codebook are position-independent, so identical state →
  identical packing).
- rollback on error: invalid prefill leaves committed KV unchanged (position
  unchanged, caches rewound).
- sequence inheritance: `create_sequence` after set_kv_precision inherits
  TurboQ4; `copy_sequence_kv` returns the dequantized view.
- decode path (single-token `step`) with packed KV: 3-step drift vs exact
  = 0.0042/0.0048/0.0051 (max abs logits delta).
- windowed decode (sinks=1, window=6) with packed KV: max abs delta 0.0048
  across 2 decode steps.
- prefill storage: `kv_storage_bytes()` = packed norms + packs only (exact=96
  → turboq4=60 on the synthetic fixture); the FP32 view is not persistent —
  `keys()`/`values()` return nullptr in TurboQ4 mode.
- packed attention kernels verified against the FP32 kernels (ops_test):
  per-head slice dequantization (norm drift < 0.5 on a width-2 slice),
  packed vs FP32 attention output within 0.1 (approximation).

Single-model full-test run: all 33 tests pass (`ctest`).

## NOT measured on the target MoE model (honest status)

The bench (`bench/turboq4_kv_bench.cpp`) refuses on this host at the
documented `ws = 400 MiB` working set (required 903,087,904 B vs available
844,656,640 B, src/memory_preflight.cpp). The same refusal recurs at every
working set large enough to hold the weights (≥ ~397 MiB): max allowed by the
preflight arithmetic today is ~344 MiB, which the engine correctly rejects as
too small for the weights (the load would fail with "weight allocation
limit"). This is the same preflight-vs-weights wall run107 recorded for
`moe_q8_real_state_test` — **not a bypass**. No override was used
(NEW_ENGINE_PREFLIGHT_OVERRIDE unused). At this instant the MoE model load is
not possible on this box; when the host has ≥ ~905 MB free, the bench can be
run with the stock defaults and the drift/storage/determinism numbers will
be reported from that output.

## Non-claims

- No parity claims (turboq4 KV is a 4-bit MSE-stage approximation, never lossless).
- No upstream TurboQuant kernel claim (independent implementation, same seed + codebook).
- No live-memory-saving *figure*: the packed cache retains only norms + packs
  (`kv_storage_bytes()` reports the logical packed state); attention reads
  dequantize the per-head slice per call. The measured savings are
  algorithmic (storage bytes) on the synthetic fixture, and live-footprint
  savings have NOT been benchmarked on the target MoE model (host preflight
  refuses the load today — see the honest status below). No bit-level parity
  or throughput claim.
- No timing claims: this host is a 2-vCPU shared box; coarse wall times are
  reported only as informational and are noisy.

## Commands

```
/tmp/model_test/ops_test               # KVCache + packed attention kernels
/tmp/model_test/llama_model_test       # TurboQ4 engine-level checks
/tmp/model_test/turboq4_kv_bench google_drive/Qwen3-0.6B-MoE-A0.5B-Q4_K_M.gguf \
  --tokens 64 --context 1024            # preflight-gated (refused today)
```

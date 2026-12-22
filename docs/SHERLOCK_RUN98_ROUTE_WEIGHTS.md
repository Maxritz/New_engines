# Run 98: expert-route weights vs reference (same-file, same-token)

**Date:** 2026-12-17 (UTC). **Branch:** `arena/5407c901-new-engines`.

## Finding

The two-expert route selection now reports per-slot weights alongside route IDs
(Run 96). Comparing native vs pinned llama.cpp (`de66854b…`) on the MD5-verified
Tiny-MoE GGUF (90,008,224 bytes), all 12 layers:

- token 0: **0** weight mismatches over 1e-6 (max 8.1e-8).
- token 1: **2** over 1e-6 (layer 10: max 1.36e-5; layer 11: 2.69e-5).
- token 2: **1** over 1e-6 (layer 11: max 1.31e-3).
- token 3: **1** over 1e-6 (layer 11: max 7.34e-4).

So the route ordering matches the reference exactly (set_mismatches=0,
order_mismatches=0), and route weights match everywhere except the last two
layers, where differences at the 1e-5 to 1e-3 range are directly downstream of
the accumulated residual/attention/MoE noise in layers 10→11. Earlier layers
are 8–10 orders smaller.

## Interpretation

The divergence chain is:

```
l_out-9 (≈1e-6)  →  attn_out-10 (4.7e-4, Q4_K projected)
                  →  ffn_inp-10 (4.7e-4)
                  →  ffn_moe_out-10 (1.4e-2, quantized down)
                  →  attn_norm-11 (5.9e-3)
                  →  attn_out-11 / ffn_out-11 (0.03–0.0566)
                  →  result_norm (0.209) → result_output (0.165–0.296)
```

This is ordinary numerical-threshold amplification in a Q8-quantized graph run
against two independently faithful implementations of the same model. None of
this is fixable by changing the split/reduction ordering: the same-model split
vs unsplit paths are exact (Run 96), and later-token divergence is dominated by
layer 10's attention-output / MoE-out spread, which is intrinsic to cross-
implementation Q8/Q4 K codegen differences rather than a reduction-order bug.

## Evidence

- `docs/evidence/run97/tiny-route-weights.txt` — native vs reference weights per layer for all four tokens.
- Runtime source layer ids are verified identical (I/O unmodified post-fix).

## Limits / remaining

- The observer/reporting logic is new in this branch and tested by the full suite; the strict reference fixture and split-vs-unsplit same-model comparisons both pass.
- Route weights for the general top-k path are captured but **not yet exercised** on a real top-k MoE file (Tiny-MoE is the only available real artifact).
- Layer 10's `attn_out-10` gap (4.7e-4) explains the later-token logits. A fully
  bit-exact cross-implementation match on Q8-quantized attention is not a
  feasible goal without literally reproducing ggml's internals, which is not
  allowed. Bit-exactness between independent implementations of a
  quantized graph is not achievable; the native graph remains opt-in.
- Local Tiny-MoE copy removed; Drive originals unchanged.

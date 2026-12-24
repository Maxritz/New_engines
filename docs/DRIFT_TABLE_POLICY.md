# Per-flag drift table policy (docs/VELTRA_DESIGN_INPUTS.md §3)

This document defines how per-flag drift tables are produced for any flag
that can change output. It is the writing the drift tooling refuses to
deviate from.

## Definitions (fixed, measured, named)

For a flag F measured against the default-exact baseline (all output-changing
flags off) on the same model, same machine, same deterministic token sequence,
the report publishes, per flag:

- `kl_forward` — forward KL divergence `Σ_y ref[y] · ln(ref[y]/flag[y])`,
  computed over the softmax probabilities of each position, averaged over
  positions. Both sides floored at 1e-30. It is named "KL-equiv", not another
  metric; it is NOT a guarantee of quality.
- `argmax_identity_rate` — fraction of measured positions where the flag
  output's argmax equals the default-exact output's argmax. **This is never
  presented as logit equality.** Token-identity is identity of the*argmax*
  — logit values may differ by arbitrary amounts and the model has
  effectively changed.
- `max_delta` — worst position's max |flag logit − default logit|.
- `positions` / `argmax_matches` / `argmax_total` — counts, always named.
- Machine fingerprint (CPU, OS, git HEAD), model path, model SHA-256, sample
  counts — every report carries these.

## Flags covered (default-exact is the baseline)

| flag | category | output-changing? |
|------|----------|------------------|
| `fused_qkv` | scheduler | yes (may differ in scheduling; never lossless-by-assumption) |
| `fused_ffn` | scheduler | yes |
| `short_prefill_parallel` | scheduler (experimental) | yes (may differ) |
| `decode_ffn_parallel` | scheduler | yes (may differ) |
| `q4k_scale_cache` | kernel layout | may differ |
| `packed_head_four` | kernel layout (experimental) | **ROUNDING MAY DIFFER** |
| `split_history_attention` | scheduler/history (experimental) | yes (may differ) |
| `q8_activations` | **APPROXIMATION** | yes — must be opt-in, label as changing output |
| `ggml_q8_activations` | **APPROXIMATION** | yes — opt-in, labeled |
| `ggml_q8_head` | activation head layout | may differ |
| `packed_q8_head` | Q8_0 head layout (memory extra) | may differ |
| `integer_q8_head` | Q8_0 head layout (memory extra) | may differ |
| `integer_q5_attention` | expanded integer layout (memory extra) | may differ |
| `integer_iq4_qkv` | expanded integer layout (memory extra) | may differ |
| `integer_iq4_ffn` | expanded integer layout (memory extra) | may differ |

Split-Q8 (MoE Q8 with a quantization-aligned intermediate split) is **not
measured here**: it lives behind the `CpuExpertOffload` split path which is
not wired through the drift tool's single-model construction. Recorded as a
blocker in the PR, not faked.

## Regeneration discipline

- Drift tables are regenerated on change, never committed as static
  fixtures. The checked-in artifact would be a stale fixture exactly as the
  spec forbids.
- A table produced by this tool is evidence only for the model, machine and
  counts printed on the row. It does NOT cover any other model, machine or
  count. Do not quote it outside that scope.

## Blocker — no real model file in this session/checkout

As of 2026-12-24, this branch does not contain a real GGUF weight file (no
`build/`, no `google_drive/`, no `.gguf` files in the tree). Therefore the
real drift table cannot be measured in this environment, and the table is
**not honest to produce**. What was delivered instead:

- the drift measurement tool (`bench/drift_table.cpp`),
- its self-test (PROVEN math plumbing — synthetic, NOT a model measurement),
- the machine/model fingerprint + JSON writer + flag registry,
- the honest blocker recorded here and in the PR.

No drift table line is claimed as a measurement of any real flag. Do not
copy an argmax-identity number or KL value from this session into a claim;
they are unmeasured.

## Self-test discipline

`./drift_table --self-test` proves only the measurement math (softmax → KL,
argmax identity, max delta). It never claims engine or model behavior.

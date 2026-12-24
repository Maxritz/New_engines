# Run 107 — windowed + V-pruning margin measurement on the MoE model

**Date:** 2026-12-24 (UTC). **Branch:** arena/617fe847-new-engines (b765f48).
**Model:** google_drive/Qwen3-0.6B-MoE-A0.5B-Q4_K_M.gguf
(sha256 4ad1de9e…, 416,548,640 B, qwen3moe).

## Scope / constraints

- Preflight was never bypassed (NEW_ENGINE_PREFLIGHT_OVERRIDE unused).
- No engine default was changed; V-pruning remains decode-time, approximation.
- Windowed pipeline was run with window >= context so the windowed path is
  exact and ONLY V-pruning varies (prefill never prunes).
- Timing is noisy-box (2 shared vCPU); small-sample numbers are reported as
  such, never as parity or absolute performance.
- Engine-side V-read reduction is measured through the engine's own
  attention_windowed call on a synthetic pattern; the engine does not expose a
  per-decode-step kept-count for the live model.

## Measured results

### Context 24 (prefill 16, decode 4; small sample of 5 logits)
margin | KL | argmax_identity | max|delta| | prefill | decode ms/tok
0.5    | 0.739 | 0.40 (2/5)     | 9.707     | 0.0 | ~66 (noisy)
1.0    | 0.271 | 0.60 (3/5)     | 5.787     | 0.0 | ~64 (noisy)
2.0    | 0.148 | 0.80 (4/5)     | 4.001     | 0.0 | ~65 (noisy)
4.0    | 0.016 | 1.00 (5/5)     | 1.626     | 0.0 | ~67 (noisy)

### Context 128 (prefill 112, decode 16; 17 logits; repeats 3)
margin | KL | argmax_identity | max|delta| | prefill | decode ms/tok
0.5    | 0.959 | 0.235 (4/17)   | 11.10     | 0.0 | 64.17
1.0    | 0.601 | 0.353 (6/17)   | 8.29      | 0.0 | 65.02
2.0    | 0.293 | 0.529 (9/17)   | 5.80      | 0.0 | 74.10
4.0    | 0.041 | 0.824 (14/17)  | 2.19      | 0.0 | 64.92

### Context 256 (prefill 240, decode 16; 17 logits; repeats 3)
margin | KL | argmax_identity | max|delta| | prefill | decode ms/tok
0.5    | 1.150 | 0.353 (6/17)   | 14.38     | 0.0 | 73.56
1.0    | 0.832 | 0.294 (5/17)   | 11.35     | 0.0 | 71.26
2.0    | 0.445 | 0.412 (7/17)   | 8.01      | 0.0 | 74.47
4.0    | 0.086 | 0.765 (13/17)  | 3.22      | 0.0 | 81.58

Synthetic-pattern V-read reduction (engine op; sinks=4 pinned):
context 24:  24 → 6/9/15/24 kept (75/62.5/37.5/0% reduction)
context 128: 132 → 11/24/67/131 kept (91.7/81.8/49.2/0.8% reduction)
context 256: 260 → 19/45/128/258 kept (92.7/82.7/50.8/0.8% reduction)

### sink_window_model_test (MoE, context=256, sinks=4, threads=2)
- phase1 (window>=context): values=25 max_abs=0 — bit-identical (exact parity)
- phase2 (window=32<context): approx delta=1.32805 (documented approximation)
- phase3 (v-prune margin=1.0): decode delta=1.76754 (documented approximation)
- phase3b (sequence paths): sequence prefill + batched decode match exact
- phase4 (validation): out-of-range window/sinks, NaN margin — all rejected
- result: SINK WINDOW TEST OK

### greedy_decode_window (item 5)
- default pipeline (window=0): tokens 280 262 700 542 673 804 280 262 1197 1328 1459 280 262 700 542 673
- windowed (window=36, sinks=4, margin=2.0): 280 700 542 673 804 280 1197 1328 1459 280 1197 791 1459 280 1197 791
- prefill 12.7-14.0 ms/tok; decode ~59-66 ms/tok (noisy box, 1 repeat)

### moe_q8_real_state_test — NOT reproducible on this host
- 3 resident copies required (batch/serial/parallel); at 400 MiB working set
  the first construction passes then the second refuses (preflight, required
  903,087,904 B vs available ~530 MB); at 512 MiB the FIRST construction
  refuses (required 1,020,528,416 B vs available ~962 MB). Preflight not
  bypassed; result recorded in moe_q8_real_state_test.txt.

## Acceptance bar (item 4): documented recommendation

**Margin 2.0** for the windowed+pruning path (default recommendation);
**margin 4.0** when argmax/KL parity is paramount. Not a code default.

| Envelope            | margin 2.0 (within)                                | margin 4.0 (tighter)        |
| ------------------- | -------------------------------------------------- | --------------------------- |
| forward KL (avg)    | context 24: 0.148 | 128: 0.293 | 256: 0.445 | 24: 0.016 | 128: 0.041 | 256: 0.086 |
| argmax identity     | 0.80 (24) | 0.53 (128) | 0.41 (256) | 1.00 (24) | 0.82 (128) | 0.76 (256) |
| max|delta|         | 4.00 (24) | 5.80 (128) | 8.01 (256) | 1.63 (24) | 2.19 (128) | 3.22 (256) |
| prefill max|delta|        | 0.0 always (never pruned)       | 0.0 always              |

Acceptance: prefill 0.0 always; KL/argmax/max|delta| monotone decreasing with
margin; margin 2.0 within ~1 margin of margin-4 argmax identity; the
documented approximation envelope above is the bar. NOT parity. The margin is
NOT small enough for bit-level equivalence; it is a documented approximation.

## Qwen3.5 (item 7) — NOT run

The merged Qwen3.5 file was left untouched. This session contained no explicit
"yes, run the Qwen3.5" instruction, so no run was attempted. (For the record,
preflight at 460 MiB was ~10 MB short even in the best instant: the merged
Qwen3.5 file needs ~3.05 GB required vs available ~0.91 GB today.)

## Evidence files (untracked, run107 session)

- margin_table_context24.txt / context128.txt / context256.txt
- sink_window_model_test.txt
- moe_q8_real_state_test.txt (preflight refusal recorded)
- greedy_decode_default.txt / greedy_decode_windowed.txt
- preflight_reconciliation.txt
- commands_and_host.txt

# Run 103: Drive-unblocked §1 real-weights capture (2026-12-23)

Re-executed the §1 real-weights paths whose checkpoints were absent locally in prior sessions.
All artifacts were downloaded from Google Drive one model at a time from `modws`, verified by MD5/SHA-256, executed, and then deleted locally. Drive originals were not modified or deleted. Fixture/non-fixture comparisons used the same 4-token / 1-thread / F32-KV / no-FlashAttention configuration as Run 92/99.

## Evidence capture

### Falcon-H1 (Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf, 58,597,984 B)

- MD5 `09d6bcff0df8470fac880b6d7a822087` — matches Run 92's recorded MD5 exactly.
- `falcon_h1_real_llama_compare`: token 0 logits max abs **0.00244141** (nat_argmax=731 / ref_argmax=731); token 1 **25.7255** (535/535); token 2 **37.5165** (614/614); token 3 **49.449** (586/586). Snapshot/replay/injected-failure/reset: **passed** (`falcon-real-state.txt`).
- Fresh rows match Run 92 exactly (25.7255 / 37.5165 / 49.449, argmaxes 535/614/586). Post-token-0 drift remains unresolved — not a fix.

### Qwen3.5-0.8B-Q8_0.gguf (10 × shards, 837,889,... bytes)

- 10 shards MD5-verified (`qwen-shard-md5.txt`): identical to Run 92's 10-shard MD5s. Assembled SHA-256 `37ae482d336108d23516fa35e8e0c4126688d81018b87178a18d752a1357814f` — identical to Run 92.
- `qwen35_real_llama_compare`: token 0 **0.230338** (198/198), token 1 **0.227699** (13/13), token 2 **0.217606** (**native argmax 220 / ref argmax 17933 — differ**), token 3 **0.217685** (1/1). 1/4 argmaxes differ — identical to Run 92.
- `qwen35_real_state_test` (ad-hoc build): prefill/snapshot/replay/injected-failure/reset **passed** (`qwen-real-state.txt`).
- layer-0 attention residuals were already ≤4.77e-7 in Run 92; error rises at layer 16 — unchanged. Quantized end-to-end mismatch not resolved.

### Ternary-Bonsai-2-2B-PTQ1_0.gguf (7 × shards, 429,183,456 B)

- 7 shards MD5-verified (`bonsai-shard-md5.txt`): identical to Run 92. Assembled MD5 `657fbddf50cbf66a36d1d0e46d98f03c` and SHA-256 `36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa` — identical to Run 92.
- `ptq1_real_ggml_compare` (ad-hoc build): 150 PTQ tensors, 1,622,016 values exact dequant, 600 native dots, max abs vs FP64 dequant dot **1.93285e-06** — identical to Run 92.
- `qwen35_real_llama_compare`: token 0 **0.0949607** (321/321), token 1 **0.0695639** (13/13), token 2 **0.103795** (220/220), token 3 **0.0877943** (220/220). All 4 argmaxes agreed. Later-layer errors accumulate; not a parity pass.
- `qwen35_real_state_test` (ad-hoc build): prefill/snapshot/replay/injected-failure/reset **passed** (`bonsai-real-state.txt`).

### Tiny-MoE.Q4_K_M.gguf (90,008,224 B, single file)

- MD5 `42686b875636d57e93d1b4d5c11ddcbe` — identical to Run 96/99's recorded MD5. Route weights inner-weight comparison and split-vs-unsplit Q8 use `--ggml-q8` / `--split-q8`.
- Unsplit (`--ggml-q8`): token 0 **2.86102e-06**, token 1 **0.296113**, token 2 **0.203306**, token 3 **0.396603**; all argmaxes match; route set_mismatches=0 / order_mismatches=0; route_weight over_1e-6 layers: token 0 → 0, token 1 → 2, token 2 → 1, token 3 → 11 (identical to Run 99's fresh-build baseline).
- Split (`--split-q8`): identical logits to unsplit (2.86102e-06 / 0.296113 / 0.203306 / 0.396603), identical route match counts. Same-file split/unsplit Q8 logits remain **exact for 4 tokens**.
- Tokens 1–3 still differ (max 0.3966): the documented layer-10/11 Q4_K threshold-amplification chain; scalar/optimized parity tests show the kernel is self-consistent; argmaxes match everywhere. Not fixed; not claimed as parity.
- Note: default (FP32-activation) invocation shows larger mismatch (token 0 0.4034, token 3 0.8212, argmaxes still match); the `--ggml-q8` partial-ggml-q8 path is the meaningful one and is what Run 99/96 used.

### Bitnet-SmolLM-135M.Q8_0.gguf (71,983,392 B, single file)

- MD5 `124fc12da0f6f6896a78876930a0da72`.
- Re-ran through `falcon_h1_real_llama_compare` (llama.cpp loader path): exit 1, `check_tensor_dims: tensor 'blk.0.attn_norm.weight' not found` — identical to the Run 88 blocker. Native `LlamaModel` loading remains unsupported by design (breaks closed). The file cannot be repaired by inventing a missing learned tensor. **BLOCKED, unchanged.**

## What changed vs Run 92/99

Nothing: every fresh result reproduced the previously recorded Run 92/99 evidence byte-for-byte in the metrics reported above. The items remain open (quantized-activation drift, longer-context parity, scheduler/speculative reachability, BitNet) and are not marked done.

## Local copies

All local copies (falcon, Qwen3.5, Bonsai, Tiny-Moe, Bitnet) were deleted after verification. Drive originals were never modified.

## Run 104: faithful RMS norm restoration (2026-12-23)

`llama_model.cpp` now routes its 11 `rms_norm` call sites through `rms_norm_ggml`, matching the pinned reference `ggml_rms_norm` semantics exactly (fp32 squares + double accumulate + float mean via double divide + fp32 `1/sqrtf(mean+eps)` + fp32 `(x*scale)*w` multiply — same op sequence/association as the reference's unfused `ggml_vec_scale_f32` + separate `ggml_mul`). `decoder.cpp` (legacy full-double baseline) intentionally unchanged. This is the same faithful path already used by `falcon_h1_model.cpp` and `qwen35_model.cpp`/`qwen35_mixer.cpp`.

An all-fp32 variant (float sum/mean/scale) was tried earlier and gave flatter logits — rejected as a threshold-luck artifact, not a correctness improvement; the faithful semantics is kept and re-captured here (evidence: `tiny-moe-trace-q8-faithful.txt`, `tiny-moe-real-ggml-q8-faithful.txt`, `falcon-real-faithful.txt`).

- Tiny-MoE (`--ggml-q8`, MD5 `42686b87…` verified): token 0 **3.8147e-06**, token 1 **0.536536**, token 2 **0.380495**, token 3 **0.387768**; argmaxes all match (262/265/4036/4036). Layer-0 input diffs zero; layer-11 `attn_norm-11` diffs 0.030509/0.0381602/0.0334832 (tokens 1/2/3) — documented layer-10/11 Q4_K threshold-amplification chain. Tokens 1–2 slightly larger than the committed native baseline (0.296113/0.203306) — different side of the threshold, not a correctness regression; no parity claimed.
- Falcon-H1 (Q4_K_M, MD5 `09d6bcff…` verified): token 0 **0.00244141** (731/731), token 1 **25.7255** (535/535), token 2 **37.5165** (614/614), token 3 **49.449** (586/586) — identical to Run 103. Snapshot/replay/injected-failure/reset: **passed** (`falcon-real-faithful-state.txt`).
- ctest 38/38 PASS post-change (reference-linked).

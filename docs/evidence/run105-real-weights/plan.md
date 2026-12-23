# Run 105 — §1 real-weights close-out plan

Date: 2026-12-23. Branch `arena/01449fe7-new-engines`. Every command below is run against the pinned reference (libllama + ggml at `de66854b32405bd7a174e32a4b7f6782cc960ed9`) and the native engine in this checkout. Files are downloaded one at a time from Google Drive into `google_drive/`, MD5-verified, used, then deleted (Drive originals untouched).

Scope (§1 of docs/CPU_EXECUTION_CHECKLIST.md): Tiny-MoE, Qwen3.5/Bonsai, Falcon-H1, graph reachability, BitNet (blocked — stays open), quantization-block/Q8-packing probes.

## Harnesses

- `multi_prompt_real_llama_compare` — NEW. N prompts × (length + decode) tokens, fresh native model per prompt, fresh reference context per round, interleaved timing. Flags: `--length`, `--decode`, `--context`, `--prompts`, `--rounds`, `--bench` (median latency), `--q8` (default; reference-faithful activation packing), `--fp32` (diagnostic), `--strict`, `--max-abs`.
- `falcon_h1_real_llama_compare` / `qwen35_real_llama_compare` — extended with `--fp32` (diagnostic: FP32-activation path, q8 packing OFF); `--strict` unchanged (reference-faithful default, q8 ON).
- `moe_real_llama_compare` — existing: `--ggml-q8` (faithful) / default (FP32 diagnostic), `--strict-q8`, `--trace-q8` (threshold/replay analysis), `--split-q8`/`--strict-split-q8`, route/weight observers.
- `falcon_h1_real_state_test`, `qwen35_real_state_test` — existing state/reset/restore/failure regressions on real weights.

## Commands per model

Falcon-H1-Tiny-Coder-90M.Q4_K_M.gguf (single file, MD5 09d6bcff…):
- `falcon_h1_real_llama_compare MODEL` — default (faithful). `falcon-real-stages.txt`, `falcon-real-faithful.txt`
- `falcon_h1_real_llama_compare MODEL --fp32` — diagnostic: shows whether post-token-0 drift is attributable to Q8 activation packing. `falcon-real-fp32.txt`
- `falcon_h1_real_state_test MODEL` — snapshot/restore/injected-failure/reset on real weights. `falcon-real-state.txt`
- `multi_prompt_real_llama_compare MODEL falcon --length 24 --decode 8 --context 48 --prompts 3` — multi-prompt parity. `falcon-multi.txt`
- `multi_prompt_real_llama_compare MODEL falcon --length 64 --decode 8 --context 96 --prompts 2` — longer context. `falcon-long.txt`
- `multi_prompt_real_llama_compare MODEL falcon --bench --rounds 5 --prompts 2 --length 16 --decode 4 --context 24` — benchmark. `falcon-bench.txt`

Qwen3.5-0.8B-Q8_0.gguf (10 × shards, total 833,592,096 B, assembled into `google_drive/Qwen3.5-0.8B-Q8_0.gguf`):
- `qwen35_real_llama_compare MODEL` — faithful. `qwen-real-faithful.txt`
- `qwen35_real_llama_compare MODEL --fp32` — diagnostic. `qwen-real-fp32.txt`
- `qwen35_real_state_test MODEL` — state/restore/failure/reset on real weights. `qwen-real-state.txt`
- `multi_prompt_real_llama_compare MODEL qwen35 --length 24 --decode 8 --context 48 --prompts 3` — multi-prompt parity. `qwen-multi.txt`
- `multi_prompt_real_llama_compare MODEL qwen35 --length 64 --decode 8 --context 96 --prompts 2` — longer context. `qwen-long.txt`
- `multi_prompt_real_llama_compare MODEL qwen35 --bench --rounds 5 --prompts 2 --length 16 --decode 4 --context 24` — benchmark. `qwen-bench.txt`

Ternary-Bonsai-2-2B-PTQ1_0.gguf (7 × shards, 429,183,456 B, assembled):
- `qwen35_real_llama_compare MODEL` — faithful. `bonsai-real-faithful.txt`
- `qwen35_real_llama_compare MODEL --fp32` — diagnostic. `bonsai-real-fp32.txt`
- `qwen35_real_state_test MODEL` — state on real weights. `bonsai-real-state.txt`
- `multi_prompt_real_llama_compare MODEL bonsai --length 24 --decode 8 --context 48 --prompts 3` — multi-prompt parity. `bonsai-multi.txt`
- `multi_prompt_real_llama_compare MODEL bonsai --bench --rounds 5 --prompts 2 --length 16 --decode 4 --context 24` — benchmark. `bonsai-bench.txt`
- (ptq1_real_ggml_compare is ggml-only; Run 103 evidence `bonsai-ptq1-ggml.txt` stands.)

Tiny-MoE.Q4_K_M.gguf (single file, MD5 42686b87…):
- `moe_real_llama_compare MODEL --ggml-q8` — faithful. `tiny-moe-real-faithful.txt`
- `moe_real_llama_compare MODEL` (default FP32-activation) — diagnostic. `tiny-moe-real-fp32.txt`
- `moe_real_llama_compare MODEL --trace-q8` — threshold-amplification analysis. `tiny-moe-trace-q8-faithful.txt`
- `multi_prompt_real_llama_compare MODEL llama --length 64 --decode 8 --context 80 --prompts 3` — multi-prompt parity. `tiny-moe-multi.txt`
- `multi_prompt_real_llama_compare MODEL llama --bench --rounds 5 --prompts 2 --length 16 --decode 4 --context 24` — benchmark. `tiny-moe-bench.txt`
- routing/split Q8: `moe_real_llama_compare MODEL --strict-split-q8` (split Q8 exact gate). `tiny-moe-split.txt`

BitNet-SmolLM-135M.Q8_0.gguf (single file, MD5 124fc12d…): BLOCKED — missing `blk.0.attn_norm.weight`. No closure. Confirm rejection. `bitnet-rejection.txt`

## Gate interpretation

- "Tokens 1–3 differ / post-token-0 drift" are recorded with the root cause identified (Q8-packing vs attention precision): `--fp32` diagnostics discriminate activation-packing from other stages.
- `--strict` gates are kept as-is; no invented thresholds.
- Checklist flips: only sub-items whose gates pass with captured evidence. Partial passes are recorded as open.

BitNet: stays [ ]. Graph reachability: assessed; hybrid models are NOT wired through LlamaModel's model-selection/tokenizer/scheduler/speculative interfaces — documented as an explicit gap; no [x] claimed.

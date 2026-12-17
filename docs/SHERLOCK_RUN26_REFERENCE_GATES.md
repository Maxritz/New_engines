# RUN-026: correctness and architecture gates, before optimization

## Decision

**Scalar numerical gate passes for the exercised dense models; architecture gate is open.** Do not claim completion or use the measured experimental Q8 wins as the FP32 reference result. No new performance kernel was added in this run. MoE, continuous batching and the full FP32 prefill GEMM architecture are not implemented. The default is FP32 activations; Q8 and ggml-style Q8 are explicitly selected, inspectable via `activation_policy()`. Approximate expert folding and speculative execution are not implemented (and hence cannot silently activate). This does not establish quality for experimental modes.

## Numerical investigation

Pinned llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, CPU only, Flash disabled, F32 stored KV, one thread. Oracle models are F32 dequantizations of the original engine GGUF using the pinned ggml library (`tests/make_reference_f32.py`); F32 engine/F32 oracle and original quantized engine/F32 oracle each passed. SHA256 original TinyLlama `58e4a0c44851897f4007f9c9018822348f7d74851790fa0ea1370ed82c36e003`, F32 `00bbac60e092acce300892fe8609e7899e164b264f9cd846f9398791aef4ec96`; Tiny-LLM original `9db93f52244f962b30bca9ca685c9aa3d388dfa6645d15eed3144fa5aa61b4af`, F32 `f21dbb73882c5b3c57a8046dd89d197aabd812d43f8c16a587b0f4e9faa2a897`.

Each run exercises 23 cases: four single-token decodes; prefill lengths 2, 3, 8, 16, 32, 48, 60 and a decode after each; and three prefix decodes followed by prefill 32 and a decode. The observer checks 12 named stages per layer, final norm, output, and all returned logits, with `abs_diff <= 0.0005 + 0.0002 * abs(reference)`, and rejects nonfinite values and missing stages. The observer retains the final Q/K graph callback of duplicate names (post-RoPE). Prefill checks only the **last position**, not all positions; later decode checks exercise the KV cache indirectly. One thread and default, non-fused strided path only. The converter uses ggml dequantization, so weight correspondence is not independently established by the gate itself.

| Engine / F32 oracle | observed tensor values per run | scalar max absolute | failures |
|---|---:|---:|---:|
| TinyLlama, original quant or F32 | 1,418,272 | 0.0000705719 | 0 |
| Tiny-LLM, original quant or F32 | 846,400 | 0.0000305176 | 0 |

An explicitly selected optimized AVX2/FMA build, same quantized engine weights/default FP32 activations, passed the same cases: TinyLlama max 0.0000572205; Tiny-LLM max 0.00000762939. This is not coverage of all optimized or experimental flags. Output is also checked separately against `llama_get_logits_ith` and is not counted again in the table. A deliberately modified engine F32 embedding caused 370,475 failures, max difference 74.321, confirming the harness can fail. Observer disabled/enabled logits matched on a fixture, and observer exceptions before and after a KV write were checked for unchanged position.

## Architecture trace and explicit gaps

`src/llama_model.cpp` has separate layer-major `prefill` and single-sequence `decode`; the latter has vector projections and per-model KV state. That is **not** continuous batching: there is no multi-request scheduler, admission/retirement, per-request independent batched KV, or real multi-sequence decode API. Naively looping models does not satisfy the requirement. MoE/Qwen architectures are rejected; expert routing/execution and model-parity validation are missing. CPU online tiled attention is not GPU FlashAttention-2.

The diagnostic-only `ENGINE_BATCH_AUDIT` build counts selected tiles on the main thread (single-thread run, default non-fused path); it does not instrument fused paths or hardware instructions, and is not a speed benchmark. 16 and 32 token findings:

* TinyLlama original quantized: all 42 observed layer-projection calls route into batched 4/8-token tiles; no fallback for those lengths.
* Tiny-LLM original: five calls use tiles, two calls (Q8_0 and Q6_K) use repeated GEMV; 32-token case 160 tile tokens and 64 fallback tokens.
* F32 models: all 42 TinyLlama or seven Tiny-LLM calls use repeated GEMV; **zero** batched tiles. `Matrix::multiply_batch` only selects tiles for IQ4_NL, Q4_K, Q5_0 and Q5_1; other types execute `multiply` per token. Non-multiples of four also have 1/2-token tails. The audit accepts only AVX2/FMA and fails if any counted token falls back. Passing does not prove efficient hardware execution, numerical parity for other paths, or architecture completeness.

These findings explain a major structural deficit, not a quantified attribution of all latency. The next implementation should first build/test F32 batched GEMM and Q8_0/Q6_K paths against the scalar gate, then design separately batched per-request GEMV decode with independent KV/scheduling and model parity. MoE requires a supported model and exact routing before any approximation. Those are substantial unfinished tasks, not enabled by a flag.

## CPU comparison (matched context, not a victory claim)

Intel virtualized shared host, two vCPUs/threads, original quantized GGUF weights, FP32 activations, no engine optimization flags, same input IDs and F32 stored KV. Alternating order, two warmups, 10 pairs for 16/32 prompts, medians below. Reference Flash on/off is explicit. On llama.cpp Flash internally casts F32 K/V to F16; engine strided attention stays F32, so on/off is not identical arithmetic. `--strict-context` verifies actual llama.cpp sequence capacity equals engine capacity. Earlier context=64 results should not be interpreted as capacity-matched: llama.cpp rounded it to 256. This table supersedes those samples.

| Model | prompt | llama Flash | prefill engine / llama ms | decode 16 engine / llama ms |
|---|---:|---|---:|---:|
| TinyLlama | 16 | on | 7.135 / 3.751 | 34.043 / 25.588 |
| TinyLlama | 16 | off | 7.688 / 7.213 | 38.704 / 23.100 |
| TinyLlama | 32 | on | 14.255 / 6.435 | 40.404 / 30.400 |
| TinyLlama | 32 | off | 11.333 / 11.454 | 37.940 / 24.804 |
| Tiny-LLM | 16 | on | 1.720 / 0.973 | 10.600 / 7.454 |
| Tiny-LLM | 16 | off | 1.665 / 1.228 | 10.107 / 8.067 |
| Tiny-LLM | 32 | on | 3.070 / 1.252 | 10.750 / 7.925 |
| Tiny-LLM | 32 | off | 2.727 / 1.412 | 10.679 / 8.034 |

TinyLlama prompt-32 Flash-off prefill difference is small amid noise; all other medians are slower, especially decode. These are total milliseconds, not ms/token. Raw samples and paired/order statistics are in `docs/evidence/run26/`, with short samples and bootstrap independence caveats. No physical Zen 3 measurement or hardware counter data.

Longer matched-context exploratory runs, only four pairs, show prefill/decode16 engine / llama ms: TinyLlama prompt 240, context 256, Flash on **100.916 / 33.707**, **47.347 / 34.440**; off **94.731 / 71.896**, **43.148 / 23.891**. Tiny-LLM prompt 512, context 768, Flash on **48.720 / 6.008**, **14.676 / 9.702**; off **45.247 / 13.690**, **12.093 / 9.283**. Reference reported context, batch and ubatch 768; these are not proof of stable production performance.

F32 weights, same strict context 256, prompt32/decode16, six pairs: TinyLlama Flash on prefill **119.562 / 8.538**, decode **211.918 / 75.279**; off **122.978 / 14.245**, **217.979 / 71.928**. Tiny-LLM on **17.143 / 2.020**, **72.924 / 19.491**; off **16.861 / 2.015**, **69.028 / 15.868**. These are F32-weight, FP32-activation baselines, not comparable to quantized-weight results as a precision-matched pair.

4096 context or prompt was not run: available models train at 256 and 1024 and the engine explicitly rejects capacity beyond training context; no RoPE scaling override or 4096-capable supported model is established. `--decode 0` permits a pure prefill benchmark when a valid model is supplied. `--max-weight-mib` makes the existing memory guard explicit for larger models. The requested 32/16/4096 meaning remains ambiguous; neither interpretation has been validated at 4096.

## Reproduce

Requires the pinned llama.cpp CPU `llama` target and its shared libs, original GGUFs, and CMake (the original local build used `PYTHONPATH=build/tools build/tools/bin/cmake`). Set `REFSRC`, `REFLIB`, and `CM` to your paths:

```sh
$CM -S . -B build/ref -DCMAKE_BUILD_TYPE=Release -DENGINE_FORCE_SCALAR=ON \
  -DLLAMA_REF_SOURCE="$REFSRC" -DGGML_REF_LIBDIR="$REFLIB"
$CM --build build/ref --target scalar_intermediate_llama_compare -j 2
python3 tests/make_reference_f32.py google_drive/tinyllama-15M-stories-Q3_K_M.gguf \
  build/tinyllama-reference-f32.gguf "$REFLIB/libggml-base.so"
build/ref/scalar_intermediate_llama_compare google_drive/tinyllama-15M-stories-Q3_K_M.gguf build/tinyllama-reference-f32.gguf
$CM -S . -B build/audit -DCMAKE_BUILD_TYPE=Release -DENGINE_BATCH_AUDIT=ON
$CM --build build/audit --target prefill_dispatch_gate -j 2
build/audit/prefill_dispatch_gate google_drive/tinyllama-15M-stories-Q3_K_M.gguf 32
$CM -S . -B build/perf -DCMAKE_BUILD_TYPE=Release -DLLAMA_REF_SOURCE="$REFSRC" -DGGML_REF_LIBDIR="$REFLIB"
$CM --build build/perf --target llama_compare -j 2
build/perf/llama_compare google_drive/tinyllama-15M-stories-Q3_K_M.gguf --no-flash --threads 2 --prefill 32 --decode 16 --context 256 --strict-context --rounds 10
```

Optionally set `ENGINE_REFERENCE_MODEL` and `ENGINE_F32_ORACLE_MODEL` to absolute paths in the scalar configuration to register `scalar_model_reference_gate` with CTest. Model files, llama.cpp and generated F32 files are not bundled. RUN-026 normal CTest 13/13, scalar model CTest 1/1, ASan/UBSan fixture and tensor tests passed (`detect_leaks=0`; no leak claim). Detailed compressed per-tensor evidence includes the expected negative run.

# Run 85: matched-precision diagnosis and CPU prefill scheduling

## What changed

The dense Llama prefill path automatically uses the existing eight-token gate/up/SiLU scheduling when the model has exactly two threads, at least 16 input tokens, and FP32 activations. This combines work into fewer worker-pool dispatches. It does not introduce activation quantization; expert routing and Qwen3-MoE remain on their existing paths. Calling `set_fused_ffn(true/false)` overrides the automatic decision. One-thread, short prefill, quantized-activation, and other-thread-count defaults stay as before. This is a heuristic, not a guarantee for all hardware or models.

Added `llama_stage_trace`, an untimed, last-position, per-stage trace for a 128-token prefill and 32 forced decode tokens. Its `--check-f32` mode rejects non-F32 reference tensors, missing stages and nonfinite values, enforces `0.0005 + 0.0002*abs(reference)` per observed value, and requires argmax agreement. The optional scalar CTest model configuration registers both this workload and the existing independent-weight-verification gate; the former alone does not establish that two files have corresponding weights. A separate model test checks automatic scheduling against explicit disablement. Files and pinned llama.cpp libraries are external and not bundled.

## Mismatch: diagnosis, not a same-file fix

With the same quantized TinyLlama file, the original two argmax disagreements recur at positions 129 and 133. At prefill position 127 the first-layer normalized input differs by only `4.77e-7` max, but Q/K/V differ by `0.05266`, `0.04044`, and `0.00834` respectively. Comparing against an independently ggml-dequantized F32-weight reference instead, those Q/K/V differences are `1.43e-6`, `1.43e-6`, `8.94e-8`. This localizes divergence to the first projections/associated arithmetic and is consistent with the engines using different activation quantization; it does not prove every difference's cause. Q/K observations are after RoPE. Both models use F32 stored KV and flash is disabled.

The actual 128+32 workload against the F32 reference passes: **2,034,912 observed values, zero tolerance failures and zero argmax mismatches**, including positions 129 and 133. This is a last-position-per-stage trace, not all prefill positions. The broader optimized intermediate oracle gate independently validates all decoded matrix values and checks 23 workloads, all prefill positions and KV consistency: 7,087,840 observed tensor values, max absolute difference `3.43323e-5`, zero failures. A negative control changing one oracle embedding value produced 1,892,301 tolerance failures, four argmax mismatches and exit status 1. See `evidence/run85/{stages-quantized,stages-f32,auto-f32-gate,oracle-stages,negative-control}.txt`. Oracle SHA-256 `00bbac60e092acce300892fe8609e7899e164b264f9cd846f9398791aef4ec96` matches the independently produced earlier oracle.

**Same-file quantized llama.cpp parity is not fixed.** The experimental ggml-Q8 activation mode made it 3 argmax mismatches and much slower here; it was not enabled. Matching a separately dequantized F32 oracle does not imply bitwise equivalence to quantized llama.cpp or show that the differences never affect quality. No quality/corpus evaluation was performed.

## Balanced prefill experiment

Pinned llama.cpp `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3`, Release, native CPU optimizations and OpenMP disabled in the reference build. Shared 2-vCPU Intel Xeon VM, two threads, context 256, 128 prefill + 32 forced decode, F32 KV, flash disabled, two warmups and eight measured rounds per process. A = auto explicitly disabled, B = automatic scheduling, process order A1/B1/B2/A2; individual rounds alternate engine/reference. Times below are process medians in milliseconds, not service TTFT. Page cache and scheduling were uncontrolled; these are not controlled-cold measurements. Models are small, trained GGUFs and are not checked into the repository.

| Model | A1 prefill | B1 | B2 | A2 | Reference prefill in B1 |
|---|---:|---:|---:|---:|---:|
| TinyLlama 15M | 37.01 | 32.90 | 32.44 | 36.34 | 24.62 |
| Tiny-LLM Q4_K_M | 6.19 | 5.39 | 5.46 | 6.19 | 2.01 |

The same comparison on both models at prefix lengths 15, 16, 17 and 128 found byte-identical last-prefill and 32 following decode logits between auto and explicit off. Synthetic tests additionally compare every prefill logit and KV contents at boundary lengths. The reference still uses different quantized activation arithmetic: TinyLlama has two same-file argmax mismatches; Tiny-LLM has one. Baseline and auto have the same measured reference-error aggregates; this is not a universal correctness guarantee. Raw process measurements, two model hashes and byte-comparison results are under `evidence/run85/auto-*` and `model-hashes.txt`.

## Decode and head experiments

No decode optimization survived the end-to-end gate. The prior nested trace is in `evidence/run84/trace-before.txt`: in one 16-token traced run, attention+KV, gate/up/down, head and pool waits are separately recorded. Pool wait is nested and trace scopes add overhead; none of these figures establish hardware bandwidth. A temporary two-row Q8 FP32 head kernel reused activation loads but regressed decode badly (A medians 50.26/47.66 ms, B 658.56/673.91 ms); it was reverted. A temporary Q/K/V shared-pool decode schedule also regressed (A 50.78/49.31 ms, B 52.92/55.30 ms), as did promoting the existing parallel FFN decode option (A 51.70/49.05 ms, B 53.11/56.90 ms). Raw A/B/B/A samples are `q8-pair-*`, `qkv-*`, `parallel-*`. These comparisons do not characterize other CPUs. The prior packed-head and F16C attempts were inconclusive (`RUN84`). No head or decode gain is claimed.

## Validation and reproduction

Release CTest, selected scalar CTests (including both F32 gates), and selected ASan/UBSan tests were run; see `ctest-*.txt`. Leak detection was disabled. Model-level exact comparisons are separate from reference arithmetic comparisons.

```sh
# Reference build/configuration and oracle converter: see RUN26 and RUN84.
cmake --build build/run85 --target llama_stage_trace auto_prefill_model_test llama_compare
python3 tests/make_reference_f32.py MODEL.gguf ORACLE-F32.gguf /path/to/libggml-base.so
build/run85/llama_stage_trace MODEL.gguf ORACLE-F32.gguf --check-f32
build/run85/auto_prefill_model_test MODEL.gguf
build/run85/llama_compare MODEL.gguf --no-flash --strict-context --threads 2 --rounds 8 --prefill 128 --decode 32 --context 256 --max-weight-mib 512 --auto-ffn
```

`llama_compare` without `--auto-ffn` explicitly disables auto for its baseline; `--fused` explicitly enables the older opt-in mode. The diagnostic and callback-instrumented gates are not performance measurements. For the registered tests set `ENGINE_FORCE_SCALAR=ON`, `LLAMA_REF_SOURCE`, `GGML_REF_LIBDIR`, `ENGINE_REFERENCE_MODEL`, and `ENGINE_F32_ORACLE_MODEL` when configuring; build the listed targets before running CTest. The external model files must be immutable.

## Remaining priorities

* Reproduce and fix (or explicitly specify) same-file quantized reference arithmetic, with direct matched-input layer-level dot-product checks, then add a strict quantized-reference regression. Do not weaken the F32 oracle to manufacture parity.
* Profile and optimize decode head, FFN and synchronization with hardware counters on target CPUs; validate any kernel against both oracle correctness and end-to-end timings. Revisit across larger models and thread counts.
* Measure true cold-start/cache behavior and repeat prefill/decode comparisons on dedicated hardware, more models, and realistic sequences before generalizing or claiming a llama.cpp inference win.
